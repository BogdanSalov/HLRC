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
    if (start == std::string::npos)
        return {};
    return s.substr(start, s.find_last_not_of(" \t\r") - start + 1);
}

inline const Keys commands{"train",   "resume",   "generate", "info",
                           "compare", "evaluate", "quantize", "experiment"};

inline Options read(const std::filesystem::path &path, const std::string &command) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("cannot open config " + path.string());
    std::map<std::string, Options> sections;
    std::string section;
    std::string line;
    int n = 0;
    while (std::getline(file, line)) {
        if (++n == 1 && line.compare(0, 3, "\xef\xbb\xbf") == 0)
            line.erase(0, 3);
        auto error = [&](const std::string &message) {
            throw std::invalid_argument(path.string() + ":" + std::to_string(n) + ": " + message);
        };
        if (line.find('\0') != std::string::npos)
            error("unexpected NUL");
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';')
            continue;
        if (line.front() == '[') {
            if (command.empty())
                error("specify train, resume, generate, evaluate, info, compare or quantize before "
                      "--config");
            if (line.back() != ']')
                error("invalid section");
            section = trim(line.substr(1, line.size() - 2));
            if (!commands.count(section) && section != "common" && section != "training" &&
                section != "architecture")
                error("unknown section " + section);
            if (!sections.emplace(section, Options{}).second)
                error("duplicate section " + section);
            continue;
        }
        if (!command.empty() && section.empty())
            error("expected section before option");
        auto sep = line.find('=');
        if (sep == std::string::npos)
            error("expected key = value");
        auto key = trim(line.substr(0, sep));
        std::replace(key.begin(), key.end(), '_', '-');
        auto value = trim(line.substr(sep + 1));
        if (!value.empty() && (value.front() == '"' || value.front() == '\'')) {
            if (value.size() < 2 || value.front() != value.back())
                error("unclosed quote");
            value = value.substr(1, value.size() - 2);
        }
        if (key.empty() || (value.empty() && key != "prompt"))
            error("empty key or value");
        if (key == "corpus" || key == "weights" || key == "best-weights" || key == "output" ||
            key == "validation-file")
            value = (path.parent_path() / value).string();
        if (!command.empty() && key == "mode")
            error("mode is selected by the command");
        if (!sections[section].emplace(key, value).second)
            error("duplicate option " + key);
    }
    if (file.bad())
        throw std::runtime_error("cannot read config " + path.string());
    if (command.empty())
        return sections[""];
    if (!sections.count(command))
        throw std::invalid_argument("missing section [" + command + "]");
    Options result{{"mode", command}};
    bool experiment = command == "experiment";
    for (const auto &[key, value] : sections["common"]) {
        if (key == "weights") {
            if (!experiment && command != "compare")
                result[key] = value;
        } else if (key == "corpus" || key == "validation-file" || key == "validation-split") {
            if (command != "quantize" && command != "generate" && command != "info")
                result[key] = value;
        } else if (key == "prompt" || key == "gen-len") {
            if (!experiment && command != "quantize" && command != "info" && command != "compare" &&
                command != "evaluate")
                result[key] = value;
        } else
            throw std::invalid_argument("invalid [common] key " + key);
    }
    if (command == "train" || command == "compare" || experiment)
        for (const auto &[key, value] : sections["architecture"]) {
            if (!modern::research::option(key))
                throw std::invalid_argument("unknown architecture option " + key);
            result[key] = value;
        }
    if (command == "train" || command == "compare" || experiment)
        for (const auto &[key, value] : sections["training"])
            result[key] = value;
    for (const auto &[key, value] : sections[command])
        result[key] = value;
    return result;
}

// Convert a single run into the existing CLI so validation and training stay shared.
inline std::vector<std::string> expand(int argc, char **argv) {
    std::string command = argv[1];
    int first = 2;
    if (command == "--config") {
        command.clear();
        first = 1;
    } else if (!commands.count(command)) {
        throw std::invalid_argument("unknown command " + command + " (see hlrc help)");
    }
    std::filesystem::path optsPath = "config.cfg";
    if (first < argc && std::string(argv[first]) == "--config") {
        if (++first >= argc)
            throw std::invalid_argument("--config requires a path");
        optsPath = argv[first++];
    }
    Options opts = read(optsPath, command);
    const auto mode = opts["mode"];
    opts.erase("mode");
    const bool experiment = mode == "experiment", train = mode == "train", resume = mode == "resume",
               compare = mode == "compare" || experiment;
    const bool eval = mode == "evaluate", quantize = mode == "quantize";
    const bool generate = mode == "generate", info = mode == "info";
    if (!train && !resume && !generate && !compare && !info && !eval && !quantize)
        throw std::invalid_argument(
            "expected mode = train, resume, generate, evaluate, info, compare or quantize");

    const Keys flags{"diagnostics", "ablate",       "half",           "no-log",    "serial",
                     "reset",       "single-scale", "static",         "symmetric", "overlap",
                     "learn-decay", "save-best",    "early-stopping", "no-cache",  "ngrams"};
    Keys allowed;
    if (experiment)
        allowed.insert({"seeds", "suite", "gen-len", "diagnostics", "lr-scheduler", "lr-patience",
                        "lr-factor", "lr-min-delta", "min-lr"});
    if (!info && !quantize) {
        auto &n = modern::research::names;
        allowed.insert(n.begin(), n.begin() + 7);
        for (auto name : modern::research::settings)
            allowed.insert(name);
    }
    if (!info)
        allowed.insert("weight-type");
    if (quantize)
        allowed.insert("output");
    if (!info && !quantize)
        allowed.insert("math");
    if (!compare)
        allowed.insert("weights");
    if (eval)
        allowed.insert({"corpus", "validation-file", "validation-split", "ablate"});
    if (!info && !compare && !eval && !quantize)
        allowed.insert({"prompt", "gen-len", "temperature", "top-k", "top-p", "seed"});
    if (train || compare || resume)
        allowed.insert({"corpus", "epochs", "validation-file", "validation-split"});
    if (train || compare || resume)
        allowed.insert({"optimizer", "norm-bound", "weight-decay"});
    if (train || resume)
        allowed.insert({"diagnostics", "ablate"});
    if (train || resume)
        allowed.insert({"lr-scheduler", "lr-patience", "lr-factor", "lr-min-delta", "min-lr"});
    if (train || compare) {
        allowed.insert({"dim", "seq-len", "anchors", "levels", "min-iters", "max-iters", "tol", "beta",
                        "lr", "batch-size", "threads"});
        allowed.insert({"half", "no-log", "serial", "reset", "single-scale", "static", "symmetric",
                        "overlap", "learn-decay", "anchor-tau", "context-gain", "fast-channels"});
        if (compare && !experiment) {
            allowed.erase("diagnostics");
            allowed.erase("ablate");
        }
        if (train)
            allowed.insert("model");
    }
    if (train || resume || compare)
        allowed.insert({"clip-norm", "warmup-steps", "ngrams"});
    if (train || resume)
        allowed.insert({"save-best", "best-weights", "early-stopping", "early-stopping-patience"});
    if (train || resume || generate)
        allowed.insert("no-cache");
    if (eval)
        allowed.insert({"diagnostics", "ngrams"});
    for (const auto &entry : opts)
        if (!allowed.count(entry.first))
            throw std::invalid_argument("option " + entry.first + " is not valid for mode " + mode);

    // Explicit command-line paths use the working directory, as in a normal CLI run.
    if (resume)
        allowed.insert({"lr", "batch-size"});
    if (resume || generate || eval)
        allowed.insert({"threads", "serial"});
    bool math_override = false;
    for (int i = first; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.compare(0, 2, "--") || !allowed.count(arg.substr(2)))
            throw std::invalid_argument("invalid override for " + mode + ": " + arg);
        auto key = arg.substr(2);
        if (key == "math" || key == "half" || key == "no-log") {
            if (math_override)
                throw std::invalid_argument("choose one arithmetic mode");
            math_override = true;
            for (auto name : {"math", "half", "no-log"})
                opts.erase(name);
        }
        if (std::find(modern::research::names.begin(), modern::research::names.begin() + 7, key) !=
                modern::research::names.begin() + 7 &&
            (i + 1 == argc || std::string(argv[i + 1]).find("--") == 0)) {
            opts[key] = "true";
            continue;
        }
        if (flags.count(key))
            opts[key] = "true";
        else {
            if (++i >= argc)
                throw std::invalid_argument("missing value for " + arg);
            opts[key] = argv[i];
        }
    }
    auto require = [&](const char *key) {
        if (opts[key].empty())
            throw std::invalid_argument("missing option " + std::string(key));
    };
    if (!compare) {
        require("weights");
        if (opts.count("best-weights") && std::filesystem::exists(opts["best-weights"]) &&
            std::filesystem::equivalent(optsPath, opts["best-weights"]))
            throw std::invalid_argument("best weights path points to config");
        if (std::filesystem::exists(opts["weights"]) &&
            std::filesystem::equivalent(optsPath, opts["weights"]))
            throw std::invalid_argument("weights path points to config");
    }
    if (train || resume || compare)
        require("corpus");
    if (resume)
        require("epochs");

    std::vector<std::string> args{argv[0]};
    if (eval)
        args.push_back("--evaluate");
    if (quantize) {
        require("weight-type");
        if (!opts.count("output")) {
            auto source = std::filesystem::path(opts["weights"]);
            opts["output"] =
                (source.parent_path() / (source.stem().string() + "_" + opts["weight-type"] + ".bin"))
                    .string();
        }
    }
    if (resume || generate || eval || quantize)
        args.push_back("--load-weights");
    if (compare)
        args.push_back(experiment ? "--experiment" : "--compare");
    if (info)
        args.push_back("--info");
    for (const auto &[key, value] : opts) {
        if (flags.count(key)) {
            if (value == "false" || value == "0")
                continue;
            if (value != "true" && value != "1")
                throw std::invalid_argument("expected true or false for " + key);
        }
        args.push_back("--" + key);
        if (!flags.count(key))
            args.push_back(value);
    }
    return args;
}
} // namespace run_config
