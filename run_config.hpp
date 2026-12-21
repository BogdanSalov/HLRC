#pragma once
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace run_config {
using Options = std::map<std::string, std::string>;
using Keys = std::set<std::string>;

inline std::string trim(const std::string &s) {
    auto start = s.find_first_not_of(" \t\r");
    if (start == std::string::npos) return {};
    return s.substr(start, s.find_last_not_of(" \t\r") - start + 1);
}

inline Options read(const std::filesystem::path &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open config " + path.string());
    Options result;
    std::string line;
    int n = 0;
    while (std::getline(file, line)) {
        if (++n == 1 && line.compare(0, 3, "\xef\xbb\xbf") == 0) line.erase(0, 3);
        auto error = [&](const std::string &message) {
            throw std::invalid_argument(path.string() + ":" + std::to_string(n) + ": " + message);
        };
        if (line.find('\0') != std::string::npos) error("unexpected NUL");
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        auto sep = line.find('=');
        if (sep == std::string::npos) error("expected key = value");
        auto key = trim(line.substr(0, sep));
        std::replace(key.begin(), key.end(), '_', '-');
        auto value = trim(line.substr(sep + 1));
        if (!value.empty() && (value.front() == '"' || value.front() == '\'')) {
            if (value.size() < 2 || value.front() != value.back()) error("unclosed quote");
            value = value.substr(1, value.size() - 2);
        }
        if (key.empty() || (value.empty() && key != "prompt")) error("empty key or value");
        if (key == "corpus" || key == "weights")
            value = (path.parent_path() / value).string();
        if (!result.emplace(key, value).second) error("duplicate option " + key);
    }
    if (file.bad()) throw std::runtime_error("cannot read config " + path.string());
    return result;
}

// Convert a single run into the existing CLI so validation and training stay shared.
inline std::vector<std::string> expand(int argc, char **argv) {
    if (argc < 3) throw std::invalid_argument("--config requires a path");
    const auto optsPath = std::filesystem::path(argv[2]);
    Options opts = read(optsPath);
    const auto mode = opts["mode"];
    opts.erase("mode");
    const bool train = mode == "train", resume = mode == "resume", compare = mode == "compare";
    const bool generate = mode == "generate", info = mode == "info";
    if (!train && !resume && !generate && !compare && !info)
        throw std::invalid_argument("expected mode = train, resume, generate, info or compare");

    const Keys flags{"half", "no-log", "serial", "reset", "single-scale", "static"};
    Keys allowed;
    if (!compare) allowed.insert("weights");
    if (!info && !compare) allowed.insert({"prompt", "gen-len"});
    if (train || compare || resume) allowed.insert({"corpus", "epochs"});
    if (train || compare) {
        allowed.insert({"dim", "seq-len", "anchors", "levels", "min-iters", "max-iters",
                        "tol", "beta", "lr", "batch-size", "threads"});
        allowed.insert(flags.begin(), flags.end());
        if (train) allowed.insert("model");
    }
    for (const auto &entry : opts)
        if (!allowed.count(entry.first))
            throw std::invalid_argument("option " + entry.first + " is not valid for mode " + mode);

    // Explicit command-line paths use the working directory, as in a normal CLI run.
    if (resume) allowed.insert({"lr", "batch-size"});
    if (resume || generate) allowed.insert({"threads", "serial"});
    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.compare(0, 2, "--") || !allowed.count(arg.substr(2)))
            throw std::invalid_argument("invalid override for " + mode + ": " + arg);
        auto key = arg.substr(2);
        if (flags.count(key)) opts[key] = "true";
        else {
            if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
            opts[key] = argv[i];
        }
    }
    auto require = [&](const char *key) {
        if (opts[key].empty()) throw std::invalid_argument("missing option " + std::string(key));
    };
    if (!compare) {
        require("weights");
        if (std::filesystem::exists(opts["weights"]) &&
            std::filesystem::equivalent(optsPath, opts["weights"]))
            throw std::invalid_argument("weights path points to config");
    }
    if (train || resume || compare) require("corpus");
    if (resume) require("epochs");

    std::vector<std::string> args{argv[0]};
    if (resume || generate) args.push_back("--load-weights");
    if (compare) args.push_back("--compare");
    if (info) args.push_back("--info");
    for (const auto &[key, value] : opts) {
        if (flags.count(key)) {
            if (value == "false" || value == "0") continue;
            if (value != "true" && value != "1")
                throw std::invalid_argument("expected true or false for " + key);
        }
        args.push_back("--" + key);
        if (!flags.count(key)) args.push_back(value);
    }
    return args;
}
} // namespace run_config
