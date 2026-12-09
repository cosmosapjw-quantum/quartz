cmake_minimum_required(VERSION 3.16)
project(othello_oracles LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(ABSL_PROPAGATE_CXX_STD ON)
add_subdirectory("${RUN_DIR}/abseil-cpp" absl EXCLUDE_FROM_ALL)
set(core "${RUN_DIR}/openspiel-8x8/open_spiel")
add_library(spiel_core STATIC
  "${core}/spiel.cc" "${core}/spiel_utils.cc" "${core}/game_parameters.cc"
  "${core}/observer.cc" "${core}/utils/usage_logging.cc")
target_include_directories(spiel_core PUBLIC "${core}/.." "${RUN_DIR}/abseil-cpp")
target_link_libraries(spiel_core PUBLIC absl::flat_hash_map absl::random_random
  absl::str_format absl::strings absl::time)
foreach(size 6 8)
  set(tree "${RUN_DIR}/openspiel-${size}x${size}")
  add_executable(oracle${size} replay.cc "${tree}/open_spiel/games/othello/othello.cc")
  target_include_directories(oracle${size} PRIVATE "${tree}")
  target_link_libraries(oracle${size} PRIVATE spiel_core)
endforeach()
