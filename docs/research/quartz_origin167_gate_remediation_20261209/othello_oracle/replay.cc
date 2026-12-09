#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include "open_spiel/spiel.h"

// Replay complete Rust games using only the registered OpenSpiel game API.
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int size = std::stoi(argv[1]);
  auto game = open_spiel::LoadGame("othello");
  if (game->NumDistinctActions() != size * size + 1) return 2;
  int games = 0, plies = 0, passes = 0;
  std::string line;
  while (std::getline(std::cin, line)) {
    auto row = nlohmann::json::parse(line);
    auto state = game->NewInitialState();
    const auto& moves = row.at("moves");
    const auto& sets = row.at("legal_trace");
    if (row.at("game") != games || moves.size() != sets.size()) return 1;
    for (size_t k = 0; k < moves.size(); ++k) {
      auto legal = state->LegalActions();
      std::sort(legal.begin(), legal.end());
      const int move = moves.at(k);
      if (state->IsTerminal() || sets.at(k) != nlohmann::json(legal) ||
          !std::binary_search(legal.begin(), legal.end(), move)) {
        std::cerr << "legal mismatch: game " << games << ", ply " << k << '\n';
        return 1;
      }
      state->ApplyAction(move);
      passes += move == size * size;
      ++plies;
    }
    if (!state->IsTerminal() || !state->LegalActions().empty() ||
        row.at("outcome_p1") != state->Returns().at(0)) {
      std::cerr << "terminal mismatch: game " << games << '\n';
      return 1;
    }
    ++games;
  }
  if (games != 500) return 1;
  std::cout << nlohmann::json({{"size", size}, {"games", games}, {"plies", plies},
                              {"passes", passes}, {"mismatches", 0}}) << '\n';
}
