#include "cli.hpp"
#include <cstdlib>
#include <string>
#include <vector>

namespace {

uint64_t parse_u64(const std::string& flag, const std::string& value) {
    try {
        size_t pos = 0;
        unsigned long long v = std::stoull(value, &pos, 10);
        if (pos != value.size()) throw std::invalid_argument("trailing characters");
        return (uint64_t)v;
    } catch (const std::exception&) {
        throw CliError("Invalid value for " + flag + ": \"" + value + "\" (expected a non-negative integer)");
    }
}

uint32_t parse_u32(const std::string& flag, const std::string& value) {
    uint64_t v = parse_u64(flag, value);
    if (v > 0xFFFFFFFFull) throw CliError("Value for " + flag + " is too large");
    return (uint32_t)v;
}

int parse_int(const std::string& flag, const std::string& value) {
    uint64_t v = parse_u64(flag, value);
    if (v > (uint64_t)INT32_MAX) throw CliError("Value for " + flag + " is too large");
    return (int)v;
}

std::string need_value(const std::vector<std::string>& args, size_t& i, const std::string& flag) {
    if (i + 1 >= args.size()) throw CliError("Missing value for " + flag);
    return args[++i];
}

} // namespace

Options parse_args(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    Options opt;

    if (args.empty()) {
        opt.mode = Mode::Help;
        return opt;
    }

    bool mode_set = false;
    auto set_mode = [&](Mode m) {
        if (mode_set && opt.mode != m) {
            throw CliError("Conflicting modes requested; pass only one of "
                            "--help / --info / --benchmark / --selftest / --hash");
        }
        opt.mode = m;
        mode_set = true;
    };

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];

        if (a == "--help" || a == "-h") {
            set_mode(Mode::Help);
        } else if (a == "--info") {
            set_mode(Mode::Info);
        } else if (a == "--benchmark") {
            set_mode(Mode::Benchmark);
        } else if (a == "--selftest") {
            set_mode(Mode::SelfTest);
        } else if (a == "--hash") {
            set_mode(Mode::Search);
            opt.hash_hex = need_value(args, i, a);
        } else if (a == "--charset") {
            opt.charset = need_value(args, i, a);
        } else if (a == "--length") {
            opt.length = parse_u32(a, need_value(args, i, a));
        } else if (a == "--batch-size") {
            opt.batch_size = parse_u64(a, need_value(args, i, a));
        } else if (a == "--max-candidates") {
            opt.max_candidates = parse_u64(a, need_value(args, i, a));
        } else if (a == "--quiet") {
            opt.quiet = true;
        } else if (a == "--benchmark-length") {
            opt.benchmark_length = parse_u32(a, need_value(args, i, a));
        } else if (a == "--benchmark-batch") {
            opt.benchmark_batch = parse_u64(a, need_value(args, i, a));
        } else if (a == "--benchmark-iterations") {
            opt.benchmark_iterations = parse_int(a, need_value(args, i, a));
        } else if (a == "--benchmark-warmup") {
            opt.benchmark_warmup = parse_int(a, need_value(args, i, a));
        } else {
            throw CliError("Unknown argument: " + a + " (see --help)");
        }
    }

    if (opt.mode == Mode::Search && opt.charset != "hex") {
        throw CliError("Unsupported --charset \"" + opt.charset + "\" (only \"hex\" is implemented)");
    }

    return opt;
}
