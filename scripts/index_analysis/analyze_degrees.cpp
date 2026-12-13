// Build and run from the repository root:
// g++ -O3 -std=c++17 scripts/index_analysis/analyze_degrees.cpp -o /tmp/analyze-degrees
// /tmp/analyze-degrees FILE.pb > degrees.json
#define main eos_statistics_main
#include "analyze_eos.cpp"
#undef main
#include <map>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: analyze_successors FILE.pb");
        int fd = open(argv[1], O_RDONLY);
        struct stat info{};
        if (fd < 0 || fstat(fd, &info) || info.st_size <= 0)
            throw std::runtime_error("cannot open input");
        auto base = static_cast<const uint8_t*>(mmap(nullptr, info.st_size, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed");
        Reader file{base, base + info.st_size};
        uint64_t states = 0, root_degree = 0, transitions = 0;
        bool use_gsam = false;
        std::map<uint64_t, uint64_t> histogram;
        histogram[0] = 0;
        while (file.p < file.end) {
            uint64_t tag = file.varint();
            if (tag == 16) use_gsam = file.varint() != 0;
            else if (tag == 74) {
                Reader state = file.message();
                uint64_t degree = 0;
                edges(state, [&](int32_t, uint64_t) { ++degree; });
                if (states == 0) root_degree = degree;
                else ++histogram[degree];
                transitions += degree;
                ++states;
            } else file.skip(tag & 7);
        }
        if (!states) throw std::runtime_error("no root state");
        uint64_t count = 0, weighted = 0;
        for (auto [degree, n] : histogram) { count += n; weighted += degree * n; }
        if (count != states - 1 || weighted != transitions - root_degree)
            throw std::runtime_error("histogram validation failed");
        std::cout << "{\"use_gsam\":" << (use_gsam ? "true" : "false")
                  << ",\"states_including_root\":" << states
                  << ",\"states_excluding_root\":" << states - 1
                  << ",\"root_outdegree\":" << root_degree
                  << ",\"transitions_including_root\":" << transitions
                  << ",\"histogram\":{";
        bool first = true;
        for (auto [degree, n] : histogram) {
            if (!first) std::cout << ',';
            first = false;
            std::cout << '"' << degree << "\":" << n;
        }
        std::cout << "}}\n";
        munmap(const_cast<uint8_t*>(base), info.st_size);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
