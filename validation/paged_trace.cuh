// Included inside namespace flux only by the explicit trace build. Synchronous
// snapshots never run inside graph capture, batch decode, verification or MTP.
struct PagedTrace {
    Device &gpu;
    const StdConfig &cfg;
    const StdSession &session;
    const int start, n;
    string root, stem;
    std::vector<bf16 *> table;

    void save(const string &path, const void *data, size_t bytes) const {
        auto f = std::fopen(path.c_str(), "wbx");
        require(f != nullptr, "Cannot create trace file " + path);
        size_t written = std::fwrite(data, 1, bytes, f);
        int status = std::fclose(f);
        require(written == bytes && status == 0, "Incomplete trace " + path);
    }

    void snapshot(const string &name, const void *src, size_t bytes) const {
        std::vector<uint8_t> buf(bytes);
        gpu.read(buf.data(), src, bytes);
        check(cudaStreamSynchronize(gpu.stream));
        save(stem + name, buf.data(), bytes);
    }

    PagedTrace(Device &dev, const StdConfig &c, const StdSession &s, int pos, int rows, const char *dir)
        : gpu(dev), cfg(c), session(s), start(pos), n(rows), root(string(dir) + "/" + std::to_string(pos)),
          table((pos + rows + StdPageTokens - 1) / StdPageTokens) {
        gpu.read(table.data(), s.table.ptr, table.size() * sizeof(bf16 *));
        check(cudaStreamSynchronize(gpu.stream));
        for (size_t i = 0; i < table.size(); ++i)
            require(table[i] == s.pages.at(i)->ptr, "Device page table disagrees with session ownership");
    }

    void begin_layer(int i, const float *hidden) {
        stem = root + "." + std::to_string(i) + ".";
        snapshot("hidden.f32", hidden, size_t(n) * cfg.hidden * sizeof(float));
    }

    void attention(int layer, const StdWork &work) {
        const int width = cfg.kv_width();
        const size_t qb = size_t(n) * cfg.q_width() * sizeof(float);
        const size_t kb = size_t(n) * width * sizeof(float);
        snapshot("q.f32", work.q, qb);
        snapshot("k.f32", work.k, kb);
        snapshot("v.f32", work.v, kb);
        snapshot("output.f32", work.attn_out, qb);

        // Export only visible rows. Never serialize uninitialized page tails,
        // other layers or the numerical values of device addresses.
        const size_t stride = cfg.kv_layer_bytes();
        std::vector<uint8_t> pages(table.size() * stride, 0);
        for (size_t i = 0; i < table.size(); ++i) {
            const auto *src = reinterpret_cast<const uint8_t *>(table[i]) + layer * stride;
            auto *dst = pages.data() + i * stride;
            const int valid = std::min(StdPageTokens, start + n - int(i) * StdPageTokens);
            const size_t row = size_t(width) * (cfg.fp8_kv ? 1 : 2);
            for (int plane = 0; plane < 2; ++plane) {
                size_t off = plane * StdPageTokens * row;
                gpu.read(dst + off, src + off, valid * row);
                if (cfg.fp8_kv) {
                    size_t scales = size_t(cfg.kv_heads) * sizeof(float);
                    off = StdPageTokens * (2 * row + plane * scales);
                    gpu.read(dst + off, src + off, valid * scales);
                }
            }
        }
        check(cudaStreamSynchronize(gpu.stream));
        save(stem + "pages.u8", pages.data(), pages.size());
        const auto &low = session.residual;
        if (low.tokens) {
            size_t plane = size_t(std::min(start + n, low.tokens)) * width;
            std::vector<bf16> data(2 * plane);
            for (int i = 0; i < 2; ++i)
                gpu.read(data.data() + i * plane, low.at(layer, i != 0, 0, width), plane * sizeof(bf16));
            check(cudaStreamSynchronize(gpu.stream));
            save(stem + "low.u16", data.data(), data.size() * sizeof(bf16));
        }
    }

    void finish(int splits, const u32 *ids) {
        string full, tokens;
        for (int i = 0; i < cfg.layers; ++i)
            if (!cfg.layer_is_linear[i])
                full += (full.empty() ? "" : ",") + std::to_string(i);
        for (int i = 0; i < n; ++i)
            tokens += (i ? "," : "") + std::to_string(ids[i]);
        char header[512];
        int len = std::snprintf(header, sizeof(header),
            R"({"start":%d,"n":%d,"hidden":%d,"layers":%d,"q_heads":%d,"kv_heads":%d,"dim":%d,)"
            R"("page":%d,"budget":%d,"kv":"%s","splits":%d,)",
            start, n, cfg.hidden, cfg.layers, cfg.q_heads, cfg.kv_heads, cfg.head_dim,
            StdPageTokens, session.residual.tokens, cfg.fp8_kv ? "fp8" : "bf16", splits);
        require(len > 0 && size_t(len) < sizeof(header), "Invalid trace header");
        string json = string(header) + "\"full\":[" + full + "],\"ids\":[" + tokens + "]}\n";
        save(root + ".json", json.data(), json.size());
    }
};
