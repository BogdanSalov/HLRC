CXXFLAGS ?= -O2 -Wall -Wextra -Werror -std=c++17
OMP ?= -fopenmp
.PHONY: test all
all: hlrc
hlrc: HLRC.cpp modern.hpp run_config.hpp training.hpp quantization.hpp $(wildcard architecture/*.hpp)
	$(CXX) $(CXXFLAGS) $(OMP) -pthread $< -o $@
%_tests: %_tests.cpp HLRC.cpp modern.hpp run_config.hpp training.hpp quantization.hpp $(wildcard architecture/*.hpp)
	$(CXX) $(CXXFLAGS) $(OMP) -pthread $< -o $@
test: hlrc HLRC_tests modern_tests architecture_tests
	./HLRC_tests
	./modern_tests
	./architecture_tests
	sh checkpoint_test.sh
	sh config_test.sh
	sh optimizer_test.sh
	sh evolution_test.sh
	sh math_test.sh
	sh quantization_test.sh
	sh architecture_test.sh
