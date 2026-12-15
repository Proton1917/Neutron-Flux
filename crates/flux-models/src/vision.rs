use std::{fs, io::Cursor, path::Path, sync::Arc};

use anyhow::{Context, Result, bail, ensure};
use data_url::DataUrl;
use image::{DynamicImage, ImageDecoder, ImageReader, imageops::FilterType};
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub image_token_id: u32,
    min_pixels: usize,
    max_pixels: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub start: usize,
    pub width: usize,
    pub height: usize,
    pub rgb: Arc<[u8]>,
    pub columns: usize,
    pub rows: usize,
}

impl Image {
    pub fn token_count(&self) -> usize {
        self.columns * self.rows
    }

    pub fn end(&self) -> usize {
        self.start + self.token_count()
    }
}

// 所有注意力层共用 T/H/W 坐标。最后一张图之后的绝对位置可直接减去偏移量。
pub fn positions(images: &[Image]) -> Result<(Vec<[u32; 3]>, u32)> {
    let mut triples = Vec::new();
    let mut cursor = 0;
    for image in images {
        ensure!(image.start >= triples.len(), "图片位置重叠");
        while triples.len() < image.start {
            triples.push([cursor; 3]);
            cursor += 1;
        }
        for y in 0..image.rows as u32 {
            for x in 0..image.columns as u32 {
                triples.push([cursor, cursor + y, cursor + x]);
            }
        }
        cursor += image.rows.max(image.columns) as u32;
    }
    let end = u32::try_from(triples.len())?;
    Ok((triples, end - cursor))
}

pub struct EncodedPrompt {
    pub tokens: Vec<u32>,
    pub images: Vec<Image>,
}

impl From<Vec<u32>> for EncodedPrompt {
    fn from(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            images: Vec::new(),
        }
    }
}

impl EncodedPrompt {
    pub fn chat(
        tokens: Vec<u32>,
        messages: &[Value],
        vision: Option<&VisionConfig>,
    ) -> Result<Self> {
        let parts: Vec<_> = messages
            .iter()
            .flat_map(|message| message["content"].as_array().into_iter().flatten())
            .filter(|part| part["type"] == "image_url")
            .collect();
        if parts.is_empty() {
            return Ok(tokens.into());
        }
        vision
            .context("当前模型没有可用的图片编码器")?
            .expand(tokens, &parts)
    }
}

impl VisionConfig {
    pub fn open(root: &Path) -> Result<Option<Self>> {
        let config: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
        let mut vision = config["vision_config"].clone();
        let path = root.join("preprocessor_config.json");
        if vision["model_type"] != "qwen4_moe_vision" || !path.is_file() {
            return Ok(None);
        }
        let processor: Value = serde_json::from_slice(&fs::read(path)?)?;
        if processor["image_processor_type"] != "Qwen2VLImageProcessorFast"
            || vision["hidden_act"] != "gelu_pytorch_tanh"
            || vision["deepstack_visual_indexes"]
                .as_array()
                .is_some_and(|v| !v.is_empty())
        {
            return Ok(None);
        }
        vision["image_token_id"] = config["image_token_id"].clone();
        vision["image_mean"] = processor["image_mean"].clone();
        vision["image_std"] = processor["image_std"].clone();
        vision["min_pixels"] = processor["size"]["shortest_edge"].clone();
        vision["max_pixels"] = processor["size"]["longest_edge"].clone();
        vision["rope_theta"] = vision["rope_parameters"]["rope_theta"]
            .as_f64()
            .unwrap_or(10000.)
            .into();
        let spec: Self = serde_json::from_value(vision).context("视觉编码器配置不完整")?;
        ensure!(
            spec.patch_size == 16
                && spec.spatial_merge_size == 2
                && spec.temporal_patch_size == 2
                && spec.in_channels == 3
                && spec.depth == 27
                && spec.hidden_size == 1152
                && spec.num_heads == 16
                && spec.intermediate_size == 4304
                && spec.num_position_embeddings == 2304
                && spec.out_hidden_size == crate::qwen4::HIDDEN
                && spec.min_pixels > 0
                && spec.min_pixels <= spec.max_pixels
                && spec.max_pixels <= 16_777_216
                && spec.image_std.iter().all(|x| *x > 0.)
                && config["text_config"]["rope_parameters"]["mrope_interleaved"] == true
                && config["text_config"]["rope_parameters"]["mrope_section"]
                    == serde_json::json!([11, 11, 10]),
            "不支持的视觉编码器或图文位置编码配置"
        );
        Ok(Some(spec))
    }

    fn dimensions(&self, width: usize, height: usize, detail: &str) -> Result<(usize, usize)> {
        ensure!(
            width.min(height) > 0 && width.max(height) <= 200 * width.min(height),
            "图片宽高比需要在 1:200 至 200:1 之间"
        );
        // 按面积限制自动档，保留截图的宽高比。高精度档使用检查点规定的上限。
        let limit = match detail {
            "high" => self.max_pixels,
            "auto" => 1_048_576,
            "low" => 512 * 512,
            other => bail!("不支持的图片精度 {other}"),
        }
        .clamp(self.min_pixels, self.max_pixels);
        let factor = self.patch_size * self.spatial_merge_size;
        let round = |x: usize| (x as f64 / factor as f64).round_ties_even() as usize * factor;
        let (w, h) = (round(width), round(height));
        let pixels = w * h;
        if (self.min_pixels..=limit).contains(&pixels) {
            return Ok((w, h));
        }
        let upscale = pixels < self.min_pixels;
        let target = if upscale { self.min_pixels } else { limit };
        let scale = (target as f64 / (width * height) as f64).sqrt() / factor as f64;
        let fit = |x: usize| {
            let blocks = x as f64 * scale;
            let count = if upscale {
                blocks.ceil()
            } else {
                blocks.floor()
            };
            count.max(1.) as usize * factor
        };
        Ok((fit(width), fit(height)))
    }

    pub fn decode(&self, bytes: &[u8], detail: &str) -> Result<Image> {
        let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        let mut decoder = reader
            .into_decoder()
            .context("无法解码图片，请使用 PNG、JPEG、WebP 或 GIF")?;
        let (w, h) = decoder.dimensions();
        ensure!(
            u64::from(w) * u64::from(h) <= 64 * 1024 * 1024
                && decoder.total_bytes() <= 256 * 1024 * 1024,
            "图片解码后过大"
        );
        let orientation = decoder.orientation()?;
        let mut image = DynamicImage::from_decoder(decoder).context("图片像素数据不完整")?;
        image.apply_orientation(orientation);
        let (width, height) =
            self.dimensions(image.width() as usize, image.height() as usize, detail)?;
        let rgb = image.into_rgb8();
        let rgb = if rgb.dimensions() == (width as u32, height as u32) {
            rgb
        } else {
            image::imageops::resize(&rgb, width as u32, height as u32, FilterType::CatmullRom)
        };
        let factor = self.patch_size * self.spatial_merge_size;
        Ok(Image {
            start: 0,
            width,
            height,
            rgb: rgb.into_raw().into(),
            columns: width / factor,
            rows: height / factor,
        })
    }

    fn decode_part(&self, part: &Value) -> Result<Image> {
        let source = &part["image_url"];
        let url = source["url"]
            .as_str()
            .or_else(|| source.as_str())
            .context("缺少 image_url.url")?;
        let data = DataUrl::process(url).map_err(|_| {
            anyhow::anyhow!(
                "请以上传附件或 data:image/...;base64 形式提供图片，本地服务不抓取远程 URL"
            )
        })?;
        ensure!(data.mime_type().type_ == "image", "data URL 必须是图片");
        let (bytes, _) = data
            .decode_to_vec()
            .map_err(|_| anyhow::anyhow!("图片 Base64 编码无效"))?;
        let detail = source["detail"]
            .as_str()
            .or_else(|| part["detail"].as_str())
            .unwrap_or("auto");
        self.decode(&bytes, detail)
    }

    fn expand(&self, tokens: Vec<u32>, parts: &[&Value]) -> Result<EncodedPrompt> {
        let mut cursor = 0;
        let mut expanded = Vec::with_capacity(tokens.len());
        let mut images = Vec::with_capacity(parts.len());
        let mut pixels = 0;
        for part in parts {
            let count = tokens[cursor..]
                .iter()
                .position(|&id| id == self.image_token_id)
                .context("图片数量与对话模板中的图像占位符不一致")?;
            expanded.extend_from_slice(&tokens[cursor..cursor + count]);
            cursor += count + 1;
            let mut image = self.decode_part(part)?;
            pixels += image.width * image.height;
            ensure!(pixels <= 64 * 1024 * 1024, "单次请求的图片总像素过多");
            image.start = expanded.len();
            expanded.resize(image.end(), self.image_token_id);
            images.push(image);
        }
        ensure!(
            !tokens[cursor..].contains(&self.image_token_id),
            "图像占位符缺少图片"
        );
        expanded.extend_from_slice(&tokens[cursor..]);
        Ok(EncodedPrompt {
            tokens: expanded,
            images,
        })
    }
}
