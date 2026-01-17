#pragma once

#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <GameEngine/Util.h>

class GameNode;
class SpecialRuleHandler;

using PreliminaryMovesSet = std::unordered_set<Vector2d, Vector2dHash>;
using PreliminaryMovesMap = std::unordered_map<Vector2d, PreliminaryMovesSet, Vector2dHash>;

using PreviousBoardStatesMap = std::unordered_map<std::vector<unsigned char>, int, VectorUCharHash>;

using ConnectedNodesMap = std::unordered_map<std::pair<Vector2d, Vector2d>, GameNode*, PairVector2dHash>;

using SpecialRulesList = std::vector<std::unique_ptr<SpecialRuleHandler>>;
