#include "hbf_stack_thermal.hpp"

#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    try {
        const auto layers = std::stoul(argv[1]);
        HbfStackThermal model(layers, std::stod(argv[2]), std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]));
        std::cout << std::setprecision(17);
        std::string command;
        while (std::cin >> command) {
            if (command == "sample") {
                std::uint64_t time;
                if (!(std::cin >> time)) return 2;
                model.advance(time);
                std::cout << time;
                for (std::size_t i = 0; i < layers; ++i) std::cout << ' ' << model.temperature_c(i);
                std::cout << '\n';
            } else {
                std::size_t layer;
                double value;
                if (!(std::cin >> layer >> value)) return 2;
                if (command == "power") model.set_power(layer, value);
                else if (command == "deposit") model.deposit(layer, value);
                else return 2;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
