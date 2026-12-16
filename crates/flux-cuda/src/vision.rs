use crate::{Model, Qwen4Model, Session, ffi};
use anyhow::{Context, Result, ensure};
use flux_models::{
    qwen4::{HIDDEN, Model as Checkpoint},
    vision::{Image, VisionConfig, positions},
};
use std::{ffi::c_void, ptr, rc::Rc};

struct Task(*mut c_void);
impl Drop for Task {
    fn drop(&mut self) {
        unsafe { ffi::nf_vision_free_task(self.0) }
    }
}

pub(super) struct Features(*mut c_void);
impl Drop for Features {
    fn drop(&mut self) {
        unsafe { ffi::nf_vision_free_features(self.0) }
    }
}

#[cfg(test)]
impl Features {
    pub(super) fn read(&self, values: &mut [u16]) -> Result<()> {
        ffi::check(unsafe { ffi::nf_vision_read(self.0, values.as_mut_ptr(), values.len()) })
    }
}

pub(super) struct Vision {
    pub(super) config: VisionConfig,
    weights: Option<Checkpoint>,
    recent: Option<(Image, Rc<Features>)>,
}

impl Vision {
    pub(super) fn new(config: VisionConfig, weights: Checkpoint) -> Self {
        Self {
            config,
            weights: Some(weights),
            recent: None,
        }
    }

    pub(super) fn encode(
        &mut self,
        model: *mut c_void,
        image: &Image,
        cache: bool,
        check: &impl Fn() -> Result<()>,
    ) -> Result<Rc<Features>> {
        check()?;
        if cache
            && let Some((previous, features)) = &self.recent
            && previous.width == image.width
            && previous.height == image.height
            && previous.rgb == image.rgb
        {
            return Ok(features.clone());
        }
        if let Some(weights) = &self.weights {
            Qwen4Model::upload(model, weights, weights.vision_tensors().collect())?;
            ffi::check(unsafe { ffi::nf_vision_load(model) })?;
            self.weights = None;
        }
        let cfg = &self.config;
        ensure!(
            image.rgb.len() == image.width * image.height * 3,
            "图像需要完整的 RGB 像素"
        );
        let mut handle = ptr::null_mut();
        // 图片缓冲区由 Rust 持有，首个同步点位于 patch 投影完成后。
        ffi::check(unsafe {
            ffi::nf_vision_start(
                model,
                image.rgb.as_ptr(),
                image.width.try_into()?,
                image.height.try_into()?,
                cfg.image_mean.as_ptr(),
                cfg.image_std.as_ptr(),
                cfg.rope_theta,
                &mut handle,
            )
        })?;
        let task = Task(handle);
        for layer in 0..cfg.depth {
            check()?;
            ffi::check(unsafe { ffi::nf_vision_step(model, task.0, layer) })?;
        }
        let mut out = ptr::null_mut();
        ffi::check(unsafe { ffi::nf_vision_finish(model, task.0, &mut out) })?;
        let features = Rc::new(Features(out));
        if cache {
            let bytes = image.rgb.len() + image.token_count() * HIDDEN * size_of::<u16>();
            self.recent = (bytes <= 16 << 20).then(|| (image.clone(), features.clone()));
        }
        Ok(features)
    }
}

impl Model {
    pub fn prepare_images(
        &mut self,
        state: &mut Session,
        images: &[Image],
        cache: bool,
        check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        let (Self::Qwen4(model), Session::Qwen4(state)) = (self, state) else {
            anyhow::bail!("当前模型架构不支持图像输入");
        };
        let vision = model.vision.as_mut().context("该检查点缺少视觉编码器")?;
        let (coords, delta) = positions(images)?;
        ffi::check(unsafe {
            ffi::nf_positions(
                state.handle,
                coords.as_ptr().cast(),
                coords.len(),
                delta as usize,
            )
        })?;
        for image in images {
            if image.end() <= state.len() {
                continue;
            }
            let features = vision.encode(model.handle, image, cache, check)?;
            // nf_attach 复制显存对象的共享所有权。处理完图片所在的最后一个分块后释放会话引用。
            ffi::check(unsafe { ffi::nf_attach(state.handle, image.start, features.0) })?;
        }
        Ok(())
    }
}
