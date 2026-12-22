#pragma once
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <ctime>
#include <cerrno>

namespace modern::research {
struct Result {
    double train = 0, val = 0, best = INFINITY, cpu = 0, wall = 0, generation = 0;
    long peak = 0;
    size_t params = 0;
    int best_epoch = 0;
};
struct Plan {
    bool enabled = false;
    std::string suite = "all", seeds = "42";
    std::vector<unsigned> seed_list() const {
        std::vector<unsigned> result;
        std::istringstream stream(seeds);
        std::string item;
        while (std::getline(stream, item, ',')) {
            if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("expected comma-separated seeds");
            auto value = std::stoull(item);
            if (value > UINT32_MAX || std::find(result.begin(), result.end(), value) != result.end())
                throw std::invalid_argument("invalid or duplicate seed");
            result.push_back(value);
        }
        if (result.empty() || seeds.back() == ',')
            throw std::invalid_argument("empty seed");
        return result;
    }
    std::vector<unsigned> variants(unsigned selected) const {
        std::vector<unsigned> masks{0};
        auto add = [&](unsigned mask) {
            if (std::find(masks.begin(), masks.end(), mask) == masks.end())
                masks.push_back(mask);
        };
        if (suite != "single" && suite != "combined" && suite != "leave-one-out" && suite != "all")
            throw std::invalid_argument("suite expects single, combined, leave-one-out or all");
        if (suite == "single" || suite == "all")
            for (unsigned bit = 1; bit <= Anderson; bit *= 2)
                if (selected & bit)
                    add(bit);
        if (suite != "single")
            add(selected);
        if (suite == "leave-one-out" || suite == "all")
            for (unsigned bit = 1; bit <= Anderson; bit *= 2)
                if (selected & bit)
                    add(selected ^ bit);
        return masks;
    }
};
// Every trial gets its own high-water mark. Fork before any OpenMP work in the parent.
template <class Run> Result isolated(Run run) {
    int channel[2];
    if (pipe(channel))
        throw std::runtime_error("experiment pipe failed");
    std::cout.flush();
    pid_t child = fork();
    if (child < 0) {
        close(channel[0]);
        close(channel[1]);
        throw std::runtime_error("experiment fork failed");
    }
    if (!child) {
        close(channel[0]);
        try {
            Result r = run();
            std::cout.flush();
            _exit(write(channel[1], &r, sizeof r) == sizeof r ? 0 : 1);
        } catch (const std::exception &e) {
            std::cerr << "trial failed: " << e.what() << std::endl;
            _exit(1);
        }
    }
    close(channel[1]);
    Result r;
    ssize_t n;
    do {
        n = read(channel[0], &r, sizeof r);
    } while (n < 0 && errno == EINTR);
    close(channel[0]);
    int status = 0;
    struct rusage usage{};
    pid_t done;
    do {
        done = wait4(child, &status, 0, &usage);
    } while (done < 0 && errno == EINTR);
    if (done != child || !WIFEXITED(status) || WEXITSTATUS(status) || n != sizeof r)
        throw std::runtime_error("experiment trial failed");
    r.peak = usage.ru_maxrss;
    return r;
}
inline double elapsed(hlrc::Clock::time_point start) {
    return std::chrono::duration<double>(hlrc::Clock::now() - start).count();
}
inline Result trial(const Config &config, const hlrc::TrainCliConfig &cli, Optimizer opt,
                    Training training, Plateau schedule, std::string_view train, std::string_view valid,
                    unsigned seed, bool diagnostics) {
    std::mt19937 rng(seed);
    Model model(config, rng, opt);
    model.training = training;
    model.diagnostics = diagnostics;
    schedule.bind(valid);
    float lr = cli.lr;
    Result r;
    for (auto &p : model.p)
        r.params += p.w.size();
    for (int ep = 1; ep <= cli.epochs; ++ep) {
        auto start = hlrc::Clock::now();
        auto before = std::clock();
        hlrc::Progress progress("experiment " + std::to_string(ep) + "/" + std::to_string(cli.epochs),
                                train.size() - 1, false);
        r.train = model.epoch(train, cli.seq_len, cli.batch_size, lr, true, &progress, cli.stride);
        r.cpu += double(std::clock() - before) / CLOCKS_PER_SEC;
        r.wall += elapsed(start);
        progress.clear();
        r.val = model.epoch(valid, cli.seq_len, 1, 0, false);
        if (r.val < r.best) {
            r.best = r.val;
            r.best_epoch = ep;
        }
        if (diagnostics)
            std::cout << "  epoch=" << ep << " loss=" << r.train << " val_loss=" << r.val
                      << " lr=" << model.last_lr << model.stats() << std::endl;
        if (model.training.warmed >= model.training.warmup)
            lr = schedule.next(r.val, lr);
    }
    if (cli.gen_len) {
        auto start = hlrc::Clock::now();
        model.generate("A", cli.seq_len, cli.gen_len, rng);
        r.generation = cli.gen_len / std::max(1e-9, elapsed(start));
    }
    return r;
}
inline int experiment(const Plan &plan, Config config, const hlrc::TrainCliConfig &cli, Optimizer opt,
                      Training training, Plateau schedule, std::string_view train,
                      std::string_view valid, bool diagnostics) {
    if (cli.epochs < 1 || valid.size() < 2 || cli.load_weights || config.kind != "hlrc")
        throw std::invalid_argument("experiment requires HLRC, validation and at least one fresh epoch");
    unsigned selected = config.arch.mask ? config.arch.mask : 511u;
    config.arch.mask = selected;
    config.arch.validate(config.d);
    if (!config.anchors && config.arch.on(Utility))
        throw std::invalid_argument("anchor-utility requires anchors");
    auto masks = plan.variants(selected);
    auto seeds = plan.seed_list();
    std::cout << "experiment trials=" << masks.size() * seeds.size() << " train_bytes=" << train.size()
              << " val_bytes=" << valid.size() << " epochs=" << cli.epochs
              << " selected=" << config.arch.label() << std::endl;
    std::map<unsigned, std::vector<double>> scores;
    for (auto seed : seeds) {
        Result base;
        for (unsigned mask : masks) {
            config.arch.mask = mask;
            std::cout << "trial seed=" << seed << " variant=" << config.arch.label() << std::endl;
            Result r = isolated([&] {
                return trial(config, cli, opt, training, schedule, train, valid, seed, diagnostics);
            });
            if (!mask)
                base = r;
            scores[mask].push_back(r.val);
            double cpu = r.cpu / std::max(1e-9, base.cpu),
                   mem = double(r.peak) / std::max(1L, base.peak);
            std::cout << std::setprecision(7) << "result variant=" << config.arch.label()
                      << " seed=" << seed << " params=" << r.params << " loss=" << r.train
                      << " val_loss=" << r.val << " delta_val=" << r.val - base.val
                      << " best_val=" << r.best << " best_epoch=" << r.best_epoch
                      << " bpb=" << r.val / std::log(2.) << " gap=" << r.val - r.train << " train_KiB_s="
                      << (train.size() - 1) * double(cli.epochs) / (1024 * std::max(1e-9, r.wall))
                      << " gen_Bps=" << r.generation << " train_cpu_s=" << r.cpu
                      << " cpu_pct=" << 100 * (cpu - 1) << " peak_KiB=" << r.peak
                      << " rss_pct=" << 100 * (mem - 1)
                      << " budget=" << (mem <= 1.50 && cpu <= 1.30 ? "ok" : "over") << std::endl;
        }
    }
    for (auto mask : masks) {
        config.arch.mask = mask;
        double sum = 0, avg = 0, sq = 0;
        for (size_t i = 0; i < seeds.size(); ++i) {
            double val = scores[mask][i], delta = val - scores[0][i];
            sum += val;
            avg += delta;
            sq += delta * delta;
        }
        double n = seeds.size();
        std::cout << "summary variant=" << config.arch.label() << " mean_val=" << sum / n
                  << " mean_delta=" << avg / n;
        if (n > 1)
            std::cout << " paired_sd=" << std::sqrt(std::max(0., (sq - avg * avg / n) / (n - 1)));
        std::cout << '\n';
    }
    if (scores.count(selected))
        for (size_t k = 0; k < names.size(); ++k) {
            unsigned bit = 1u << k;
            if (!(selected & bit) || !scores.count(selected ^ bit))
                continue;
            double benefit = 0;
            for (size_t i = 0; i < seeds.size(); ++i)
                benefit += scores[selected ^ bit][i] - scores[selected][i];
            std::cout << "contribution=" << names[k] << " val_loss_reduction=" << benefit / seeds.size()
                      << '\n';
        }
    return 0;
}
} // namespace modern::research
