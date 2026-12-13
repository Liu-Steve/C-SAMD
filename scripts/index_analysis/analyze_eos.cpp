// Build: g++ -O3 -std=c++17 scripts/index_analysis/analyze_eos.cpp -o /tmp/sam-eos
// Run: /tmp/sam-eos FILE.pb EOS_TOKEN_ID
// Counts root-to-state paths using full State.edge transitions, excluding root.
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct Reader {
    const uint8_t *p, *end;
    uint64_t varint() {
        uint64_t value = 0;
        for (unsigned shift = 0; shift < 64 && p < end; shift += 7) {
            uint8_t b = *p++;
            if (shift == 63 && b > 1) throw std::runtime_error("varint overflow");
            value |= uint64_t(b & 127) << shift;
            if (!(b & 128)) return value;
        }
        throw std::runtime_error("invalid varint");
    }
    Reader message() {
        uint64_t size = varint();
        if (size > uint64_t(end - p)) throw std::runtime_error("truncated message");
        Reader sub{p, p + size};
        p += size;
        return sub;
    }
    void skip(unsigned wire) {
        if (wire == 0) { varint(); return; }
        if (wire == 2) { message(); return; }
        unsigned size = wire == 1 ? 8 : wire == 5 ? 4 : 0;
        if (!size || end - p < size) throw std::runtime_error("invalid wire field");
        p += size;
    }
};

struct Span { uint64_t begin, end; };

template<class F>
void edges(Reader state, F visit) {
    while (state.p < state.end) {
        uint64_t tag = state.varint();
        if (tag == (5 * 8 + 2)) {
            Reader edge = state.message();
            int32_t token = 0;
            uint64_t dest = 0;
            while (edge.p < edge.end) {
                uint64_t etag = edge.varint();
                if (etag == 8) token = int32_t(edge.varint());
                else if (etag == 16) dest = edge.varint();
                else edge.skip(etag & 7);
            }
            visit(token, dest);
        } else state.skip(tag & 7);
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: sam-eos FILE.pb EOS_TOKEN_ID");
        const long long eos_arg = std::stoll(argv[2]);
        if (eos_arg < 0 || eos_arg > INT32_MAX) throw std::runtime_error("invalid EOS ID");
        const int32_t eos = int32_t(eos_arg);
        int fd = open(argv[1], O_RDONLY);
        struct stat info{};
        if (fd < 0 || fstat(fd, &info) || info.st_size <= 0)
            throw std::runtime_error("cannot open input");
        auto base = static_cast<const uint8_t*>(mmap(nullptr, info.st_size, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed");
        Reader file{base, base + info.st_size};
        std::vector<Span> states;
        bool use_gsam = false;
        uint64_t version = 0, input_bytes = 0;
        while (file.p < file.end) {
            uint64_t tag = file.varint();
            if (tag == 8) version = file.varint();
            else if (tag == 16) use_gsam = file.varint() != 0;
            else if (tag == 58) {
                Reader ids = file.message();
                input_bytes += ids.end - ids.p;
            } else if (tag == 74) {
                Reader state = file.message();
                states.push_back({uint64_t(state.p - base), uint64_t(state.end - base)});
            } else file.skip(tag & 7);
        }
        if (states.empty() || states.size() > UINT32_MAX)
            throw std::runtime_error("invalid state count");
        std::cerr << "Indexed " << states.size() << " states; reading indegrees\n";
        auto reader = [&](uint32_t v) { return Reader{base + states[v].begin, base + states[v].end}; };
        std::vector<uint32_t> indegree(states.size(), 0), queue;
        std::vector<uint8_t> flags(states.size(), 0);
        uint64_t edge_count = 0, eos_edges = 0;
        for (uint32_t v = 0; v < states.size(); ++v) {
            edges(reader(v), [&](int32_t token, uint64_t dest) {
                if (dest >= states.size()) throw std::runtime_error("invalid destination");
                if (indegree[dest] == UINT32_MAX) throw std::runtime_error("indegree overflow");
                ++indegree[dest];
                ++edge_count;
                eos_edges += token == eos;
            });
        }
        queue.reserve(states.size());
        for (uint32_t v = 0; v < states.size(); ++v)
            if (!indegree[v]) queue.push_back(v);
        // Bit 0: an EOS-free path exists; bit 1: an EOS-containing path exists.
        flags[0] = 1;
        std::cerr << "Propagating flags along " << edge_count << " transitions\n";
        for (size_t i = 0; i < queue.size(); ++i) {
            uint32_t v = queue[i];
            edges(reader(v), [&](int32_t token, uint64_t dest) {
                flags[dest] |= token == eos ? (flags[v] ? 2 : 0) : flags[v];
                if (!--indegree[dest]) queue.push_back(uint32_t(dest));
            });
        }
        if (queue.size() != states.size()) throw std::runtime_error("transition graph has a cycle");
        uint64_t counts[4]{};
        for (size_t v = 1; v < states.size(); ++v) ++counts[flags[v]];
        if (counts[0]) throw std::runtime_error("states unreachable from root");
        uint64_t total = states.size() - 1;
        auto percent = [&](uint64_t count) { return total ? 100.0 * count / total : 0.0; };
        std::cout << std::fixed << std::setprecision(9)
                  << "{\n  \"eos_token_id\": " << eos
                  << ",\n  \"file_version\": " << version
                  << ",\n  \"use_gsam\": " << (use_gsam ? "true" : "false")
                  << ",\n  \"packed_input_ids_bytes\": " << input_bytes
                  << ",\n  \"total_states_including_root\": " << states.size()
                  << ",\n  \"total_states_excluding_root\": " << total
                  << ",\n  \"transitions\": " << edge_count
                  << ",\n  \"eos_transitions\": " << eos_edges
                  << ",\n  \"all_contain_eos\": {\"count\": " << counts[2] << ", \"percent\": " << percent(counts[2]) << "}"
                  << ",\n  \"none_contain_eos\": {\"count\": " << counts[1] << ", \"percent\": " << percent(counts[1]) << "}"
                  << ",\n  \"mixed\": {\"count\": " << counts[3] << ", \"percent\": " << percent(counts[3]) << "}\n}\n";
        munmap(const_cast<uint8_t*>(base), info.st_size);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
