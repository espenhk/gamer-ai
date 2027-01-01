# Experiment: long_dqn_mtb

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-01 21:22:54
- **End:** 2027-01-01 21:43:55
- **Total runtime:** 21m 00.8s

| Phase | Duration |
|-------|----------|
| Greedy | 20m 53.2s |

## Run Parameters

### Code Version

`0.10.12+gde55eba`

### Training

| Parameter | Value |
|-----------|-------|
| track | sc2_MoveToBeacon |
| map_name | MoveToBeacon |
| policy_type | sc2_neural_dqn |
| obs_spec_preset | minigame |
| n_sims | 20000 |
| patience | 0 |
| policy_params | {'hidden_sizes': [32, 32], 'epsilon_decay_steps': 300000, 'epsilon_start': 1.0, 'epsilon_end': 0.05, 'replay_buffer_size': 50000, 'min_replay_size': 2000, 'batch_size': 64, 'target_update_freq': 200, 'learning_rate': 0.001, 'gamma': 0.99, '_agent_race': 'terran'} |
| agent_race | terran |
| step_mul | 8 |
| in_game_episode_s | 600.0 |
| screen_size | 64 |
| minimap_size | 64 |
| enable_belief | False |
| self_play | False |
| initial_extreme_random_fraction | 0.0 |
| log_stats_every_n_sims | 50 |

### Reward Config

| Parameter | Value |
|-----------|-------|
| score_weight | 1.0 |
| beacon_distance_weight | 1.0 |
| win_bonus | 0.0 |
| loss_penalty | 0.0 |
| step_penalty | 0.0 |
| economy_weight | 0.0 |
| resource_banking_penalty | 0.0 |
| mineral_banking_threshold | 300.0 |
| gas_banking_threshold | 200.0 |
| idle_worker_penalty | 0.0 |
| new_action_unlock_bonus | 0.0 |
| attack_bonus | 0.0 |
| attack_move_bonus | 0.0 |
| click_attack_bonus | 0.0 |
| attack_friendly_penalty | 0.0 |
| unit_loss_penalty | 0.0 |
| damage_taken_penalty | 0.0 |
| move_exploration_bonus | 0.0 |
| move_repeat_penalty | 0.0 |
| move_self_penalty | 0.0 |
| move_exploration_grid_size | 8 |
| move_exploration_decay_steps | 120 |
| idle_bonus | 0.0 |
| idle_penalty | 0.0 |
| click_attack_cooldown_steps | 8 |
| small_selection_bonus | 0.0 |
| supply_block_penalty | 0.0 |
| supply_growth_bonus | 0.0 |
| worker_growth_bonus | 0.0 |
| army_growth_bonus | 0.0 |
| tech_building_bonus | 0.0 |
| expansion_bonus | 0.0 |
| scout_bonus | 0.0 |
| new_action_usage_bonus | 0.0 |
| build_bonus | 0.0 |
| build_repeat_penalty | 0.0 |
| train_bonus | 0.0 |
| train_repeat_penalty | 0.0 |

## Greedy Phase

Best reward: **+4.7**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
| 5001 |     +1.0 | 240    | finish       | **NEW BEST** |
| 5002 |     +1.5 | 240    | finish       | **NEW BEST** |
| 5003 |     +0.1 | 240    | finish       |  |
| 5004 |     -0.3 | 240    | finish       |  |
| 5005 |     -0.1 | 240    | finish       |  |
| 5006 |     +0.3 | 240    | finish       |  |
| 5007 |     +0.3 | 240    | finish       |  |
| 5008 |     +0.3 | 240    | finish       |  |
| 5009 |     +0.0 | 240    | finish       |  |
| 5010 |     +1.5 | 240    | finish       |  |
| 5011 |     +2.6 | 240    | finish       | **NEW BEST** |
| 5012 |     +1.6 | 240    | finish       |  |
| 5013 |     +1.6 | 240    | finish       |  |
| 5014 |     +0.1 | 240    | finish       |  |
| 5015 |     +0.3 | 240    | finish       |  |
| 5016 |     -0.2 | 240    | finish       |  |
| 5017 |     +0.2 | 240    | finish       |  |
| 5018 |     -0.1 | 240    | finish       |  |
| 5019 |     +1.5 | 240    | finish       |  |
| 5020 |     +1.3 | 240    | finish       |  |
| 5021 |     -0.4 | 240    | finish       |  |
| 5022 |     +1.6 | 240    | finish       |  |
| 5023 |     +0.8 | 240    | finish       |  |
| 5024 |     -0.4 | 240    | finish       |  |
| 5025 |     +1.4 | 240    | finish       |  |
| 5026 |     +0.2 | 240    | finish       |  |
| 5027 |     -0.2 | 240    | finish       |  |
| 5028 |     -0.1 | 240    | finish       |  |
| 5029 |     +0.5 | 240    | finish       |  |
| 5030 |     -0.3 | 240    | finish       |  |
| 5031 |     +0.1 | 240    | finish       |  |
| 5032 |     -0.0 | 240    | finish       |  |
| 5033 |     -0.1 | 240    | finish       |  |
| 5034 |     +1.3 | 240    | finish       |  |
| 5035 |     +0.3 | 240    | finish       |  |
| 5036 |     -0.4 | 240    | finish       |  |
| 5037 |     -0.0 | 240    | finish       |  |
| 5038 |     +1.4 | 240    | finish       |  |
| 5039 |     +2.1 | 240    | finish       |  |
| 5040 |     -0.3 | 240    | finish       |  |
| 5041 |     +2.9 | 240    | finish       | **NEW BEST** |
| 5042 |     +0.0 | 240    | finish       |  |
| 5043 |     -0.1 | 240    | finish       |  |
| 5044 |     -0.2 | 240    | finish       |  |
| 5045 |     +1.0 | 240    | finish       |  |
| 5046 |     +0.0 | 240    | finish       |  |
| 5047 |     -0.1 | 240    | finish       |  |
| 5048 |     +2.6 | 240    | finish       |  |
| 5049 |     -0.1 | 240    | finish       |  |
| 5050 |     -0.2 | 240    | finish       |  |
| 5051 |     +3.2 | 240    | finish       | **NEW BEST** |
| 5052 |     +0.1 | 240    | finish       |  |
| 5053 |     +1.1 | 240    | finish       |  |
| 5054 |     -0.0 | 240    | finish       |  |
| 5055 |     +1.0 | 240    | finish       |  |
| 5056 |     -0.2 | 240    | finish       |  |
| 5057 |     +1.7 | 240    | finish       |  |
| 5058 |     +0.3 | 240    | finish       |  |
| 5059 |     +2.9 | 240    | finish       |  |
| 5060 |     -0.5 | 240    | finish       |  |
| 5061 |     +0.1 | 240    | finish       |  |
| 5062 |     +0.4 | 240    | finish       |  |
| 5063 |     +1.2 | 240    | finish       |  |
| 5064 |     +4.7 | 240    | finish       | **NEW BEST** |
| 5065 |     -0.3 | 240    | finish       |  |
| 5066 |     -0.1 | 240    | finish       |  |
| 5067 |     +1.4 | 240    | finish       |  |
| 5068 |     +0.2 | 240    | finish       |  |
| 5069 |     +0.2 | 240    | finish       |  |
| 5070 |     -0.4 | 240    | finish       |  |
| 5071 |     +1.2 | 240    | finish       |  |
| 5072 |     -0.6 | 240    | finish       |  |
| 5073 |     -0.0 | 240    | finish       |  |
| 5074 |     -0.1 | 240    | finish       |  |
| 5075 |     +4.3 | 240    | finish       |  |
| 5076 |     +3.1 | 240    | finish       |  |
| 5077 |     -0.4 | 240    | finish       |  |
| 5078 |     +0.4 | 240    | finish       |  |
| 5079 |     +1.4 | 240    | finish       |  |
| 5080 |     +1.2 | 240    | finish       |  |
| 5081 |     +2.8 | 240    | finish       |  |
| 5082 |     +3.1 | 240    | finish       |  |
| 5083 |     +1.2 | 240    | finish       |  |
| 5084 |     -0.4 | 240    | finish       |  |
| 5085 |     +1.4 | 240    | finish       |  |
| 5086 |     +1.1 | 240    | finish       |  |
| 5087 |     +1.3 | 240    | finish       |  |
| 5088 |     +2.6 | 240    | finish       |  |
| 5089 |     +1.6 | 240    | finish       |  |
| 5090 |     +0.1 | 240    | finish       |  |
| 5091 |     +1.1 | 240    | finish       |  |
| 5092 |     -0.0 | 240    | finish       |  |
| 5093 |     +0.6 | 240    | finish       |  |
| 5094 |     +0.2 | 240    | finish       |  |
| 5095 |     +2.7 | 240    | finish       |  |
| 5096 |     -0.4 | 240    | finish       |  |
| 5097 |     -0.3 | 240    | finish       |  |
| 5098 |     +2.7 | 240    | finish       |  |
| 5099 |     +1.8 | 240    | finish       |  |
| 5100 |     -0.1 | 240    | finish       |  |
| 5101 |     -0.3 | 240    | finish       |  |
| 5102 |     -0.5 | 240    | finish       |  |
| 5103 |     +2.7 | 240    | finish       |  |
| 5104 |     -0.1 | 240    | finish       |  |
| 5105 |     +0.0 | 240    | finish       |  |
| 5106 |     -0.1 | 240    | finish       |  |
| 5107 |     -0.3 | 240    | finish       |  |
| 5108 |     -0.0 | 240    | finish       |  |
| 5109 |     +1.2 | 240    | finish       |  |
| 5110 |     -0.4 | 240    | finish       |  |
| 5111 |     +1.1 | 240    | finish       |  |
| 5112 |     +2.8 | 240    | finish       |  |
| 5113 |     +0.1 | 240    | finish       |  |
| 5114 |     +3.7 | 240    | finish       |  |
| 5115 |     +1.3 | 240    | finish       |  |
| 5116 |     -0.4 | 240    | finish       |  |
| 5117 |     -0.3 | 240    | finish       |  |
| 5118 |     +1.4 | 240    | finish       |  |
| 5119 |     +0.1 | 240    | finish       |  |
| 5120 |     +1.2 | 240    | finish       |  |
| 5121 |     -0.1 | 240    | finish       |  |
| 5122 |     -0.2 | 240    | finish       |  |
| 5123 |     -0.4 | 240    | finish       |  |
| 5124 |     -0.2 | 240    | finish       |  |
| 5125 |     -0.1 | 240    | finish       |  |
| 5126 |     -0.1 | 240    | finish       |  |
| 5127 |     +0.1 | 240    | finish       |  |
| 5128 |     +0.0 | 240    | finish       |  |
| 5129 |     +1.2 | 240    | finish       |  |
| 5130 |     +0.4 | 240    | finish       |  |
| 5131 |     -0.1 | 240    | finish       |  |
| 5132 |     +1.2 | 240    | finish       |  |
| 5133 |     +0.8 | 240    | finish       |  |
| 5134 |     +0.1 | 240    | finish       |  |
| 5135 |     +1.3 | 240    | finish       |  |
| 5136 |     -0.5 | 240    | finish       |  |
| 5137 |     +1.3 | 240    | finish       |  |
| 5138 |     +1.9 | 240    | finish       |  |
| 5139 |     -0.4 | 240    | finish       |  |
| 5140 |     +1.3 | 240    | finish       |  |
| 5141 |     +0.4 | 240    | finish       |  |
| 5142 |     +0.5 | 240    | finish       |  |
| 5143 |     +1.3 | 240    | finish       |  |
| 5144 |     +0.4 | 240    | finish       |  |
| 5145 |     +1.5 | 240    | finish       |  |
| 5146 |     +2.5 | 240    | finish       |  |
| 5147 |     +2.7 | 240    | finish       |  |
| 5148 |     +1.4 | 240    | finish       |  |
| 5149 |     +0.1 | 240    | finish       |  |
| 5150 |     +2.8 | 240    | finish       |  |
| 5151 |     +1.7 | 240    | finish       |  |
| 5152 |     +3.8 | 240    | finish       |  |
| 5153 |     +0.9 | 240    | finish       |  |
| 5154 |     +1.4 | 240    | finish       |  |
| 5155 |     -0.4 | 240    | finish       |  |
| 5156 |     -0.0 | 240    | finish       |  |
| 5157 |     +1.5 | 240    | finish       |  |
| 5158 |     -0.2 | 240    | finish       |  |
| 5159 |     -0.1 | 240    | finish       |  |
| 5160 |     +1.5 | 240    | finish       |  |
| 5161 |     +0.9 | 240    | finish       |  |
| 5162 |     -0.2 | 240    | finish       |  |
| 5163 |     +2.7 | 240    | finish       |  |
| 5164 |     +0.1 | 240    | finish       |  |
| 5165 |     +1.3 | 240    | finish       |  |
| 5166 |     +2.8 | 240    | finish       |  |
| 5167 |     +0.3 | 240    | finish       |  |
| 5168 |     +1.4 | 240    | finish       |  |
| 5169 |     -0.3 | 240    | finish       |  |
| 5170 |     +0.0 | 240    | finish       |  |
| 5171 |     +1.6 | 240    | finish       |  |
| 5172 |     -0.4 | 240    | finish       |  |
| 5173 |     -0.2 | 240    | finish       |  |
| 5174 |     +1.4 | 240    | finish       |  |
| 5175 |     -0.1 | 240    | finish       |  |
| 5176 |     +0.1 | 240    | finish       |  |
| 5177 |     -0.1 | 240    | finish       |  |
| 5178 |     +1.7 | 240    | finish       |  |
| 5179 |     +0.0 | 240    | finish       |  |
| 5180 |     +0.7 | 240    | finish       |  |
| 5181 |     +1.0 | 240    | finish       |  |
| 5182 |     -0.0 | 240    | finish       |  |
| 5183 |     +0.2 | 240    | finish       |  |
| 5184 |     -0.4 | 240    | finish       |  |
| 5185 |     -0.2 | 240    | finish       |  |
| 5186 |     +0.4 | 240    | finish       |  |
| 5187 |     -0.6 | 240    | finish       |  |
| 5188 |     +0.3 | 240    | finish       |  |
| 5189 |     -0.1 | 240    | finish       |  |
| 5190 |     +0.0 | 240    | finish       |  |
| 5191 |     -0.1 | 240    | finish       |  |
| 5192 |     +1.3 | 240    | finish       |  |
| 5193 |     +0.1 | 240    | finish       |  |
| 5194 |     -0.2 | 240    | finish       |  |
| 5195 |     -0.1 | 240    | finish       |  |
| 5196 |     +4.5 | 240    | finish       |  |
| 5197 |     +2.2 | 240    | finish       |  |
| 5198 |     +0.1 | 240    | finish       |  |
| 5199 |     +2.3 | 240    | finish       |  |
| 5200 |     +0.9 | 240    | finish       |  |
| 5201 |     +0.1 | 240    | finish       |  |
| 5202 |     +1.0 | 240    | finish       |  |
| 5203 |     +1.9 | 240    | finish       |  |
| 5204 |     +0.2 | 240    | finish       |  |
| 5205 |     +1.7 | 240    | finish       |  |
| 5206 |     -0.2 | 240    | finish       |  |
| 5207 |     +0.2 | 240    | finish       |  |
| 5208 |     +0.2 | 240    | finish       |  |
| 5209 |     +0.4 | 240    | finish       |  |
| 5210 |     +0.7 | 240    | finish       |  |
| 5211 |     +0.1 | 240    | finish       |  |
| 5212 |     +0.0 | 240    | finish       |  |
| 5213 |     -0.1 | 240    | finish       |  |
| 5214 |     +0.1 | 240    | finish       |  |
| 5215 |     +0.4 | 240    | finish       |  |
| 5216 |     +1.3 | 240    | finish       |  |
| 5217 |     +2.9 | 240    | finish       |  |
| 5218 |     -0.3 | 240    | finish       |  |
| 5219 |     +1.9 | 240    | finish       |  |
| 5220 |     +2.7 | 240    | finish       |  |
| 5221 |     +0.2 | 240    | finish       |  |
| 5222 |     +1.0 | 240    | finish       |  |
| 5223 |     +4.0 | 240    | finish       |  |
| 5224 |     -0.0 | 240    | finish       |  |
| 5225 |     -0.6 | 240    | finish       |  |
| 5226 |     +0.0 | 240    | finish       |  |
| 5227 |     -0.3 | 240    | finish       |  |
| 5228 |     +4.5 | 240    | finish       |  |
| 5229 |     -0.3 | 240    | finish       |  |
| 5230 |     +2.1 | 240    | finish       |  |
| 5231 |     +0.1 | 240    | finish       |  |
| 5232 |     +0.3 | 240    | finish       |  |
| 5233 |     +0.1 | 240    | finish       |  |
| 5234 |     +2.0 | 240    | finish       |  |
| 5235 |     -0.4 | 240    | finish       |  |
| 5236 |     +1.3 | 240    | finish       |  |
| 5237 |     -0.2 | 240    | finish       |  |
| 5238 |     +0.1 | 240    | finish       |  |
| 5239 |     +2.8 | 240    | finish       |  |
| 5240 |     +2.7 | 240    | finish       |  |
| 5241 |     +0.1 | 240    | finish       |  |
| 5242 |     -0.1 | 240    | finish       |  |
| 5243 |     +2.4 | 240    | finish       |  |
| 5244 |     +1.1 | 240    | finish       |  |
| 5245 |     -0.3 | 240    | finish       |  |
| 5246 |     +0.8 | 240    | finish       |  |
| 5247 |     +0.1 | 240    | finish       |  |
| 5248 |     -0.3 | 240    | finish       |  |
| 5249 |     +1.6 | 240    | finish       |  |
| 5250 |     +1.8 | 240    | finish       |  |
| 5251 |     +0.9 | 240    | finish       |  |
| 5252 |     +1.5 | 240    | finish       |  |
| 5253 |     +0.0 | 240    | finish       |  |
| 5254 |     +1.5 | 240    | finish       |  |
| 5255 |     +1.1 | 240    | finish       |  |
| 5256 |     +1.5 | 240    | finish       |  |
| 5257 |     +1.2 | 240    | finish       |  |
| 5258 |     -0.0 | 240    | finish       |  |
| 5259 |     +0.5 | 240    | finish       |  |
| 5260 |     +1.3 | 240    | finish       |  |
| 5261 |     +0.2 | 240    | finish       |  |
| 5262 |     -0.3 | 240    | finish       |  |
| 5263 |     -0.1 | 240    | finish       |  |
| 5264 |     -0.3 | 240    | finish       |  |
| 5265 |     -0.2 | 240    | finish       |  |
| 5266 |     +2.6 | 240    | finish       |  |
| 5267 |     -0.3 | 240    | finish       |  |
| 5268 |     +1.5 | 240    | finish       |  |
| 5269 |     -0.1 | 240    | finish       |  |
| 5270 |     -0.2 | 240    | finish       |  |
| 5271 |     +0.0 | 240    | finish       |  |
| 5272 |     +0.3 | 240    | finish       |  |
| 5273 |     -0.3 | 240    | finish       |  |
| 5274 |     +1.4 | 240    | finish       |  |
| 5275 |     -0.3 | 240    | finish       |  |
| 5276 |     -0.4 | 240    | finish       |  |
| 5277 |     -0.6 | 240    | finish       |  |
| 5278 |     +1.2 | 240    | finish       |  |
| 5279 |     +0.5 | 240    | finish       |  |
| 5280 |     -0.6 | 240    | finish       |  |
| 5281 |     +0.1 | 240    | finish       |  |
| 5282 |     +0.4 | 240    | finish       |  |
| 5283 |     -0.3 | 240    | finish       |  |
| 5284 |     +0.2 | 240    | finish       |  |
| 5285 |     -0.1 | 240    | finish       |  |
| 5286 |     -0.4 | 240    | finish       |  |
| 5287 |     +0.3 | 240    | finish       |  |
| 5288 |     +1.3 | 240    | finish       |  |
| 5289 |     +1.2 | 240    | finish       |  |
| 5290 |     +0.2 | 240    | finish       |  |
| 5291 |     +1.4 | 240    | finish       |  |
| 5292 |     -0.3 | 240    | finish       |  |
| 5293 |     +1.1 | 240    | finish       |  |
| 5294 |     -0.2 | 240    | finish       |  |
| 5295 |     +1.6 | 240    | finish       |  |
| 5296 |     +1.5 | 240    | finish       |  |
| 5297 |     +1.3 | 240    | finish       |  |
| 5298 |     -0.0 | 240    | finish       |  |
| 5299 |     +0.4 | 240    | finish       |  |
| 5300 |     -0.1 | 240    | finish       |  |
| 5301 |     -0.2 | 240    | finish       |  |
| 5302 |     +1.6 | 240    | finish       |  |
| 5303 |     +0.1 | 240    | finish       |  |
| 5304 |     +3.3 | 240    | finish       |  |
| 5305 |     -0.0 | 240    | finish       |  |
| 5306 |     -0.1 | 240    | finish       |  |
| 5307 |     +1.6 | 240    | finish       |  |
| 5308 |     -0.0 | 240    | finish       |  |
| 5309 |     -0.0 | 240    | finish       |  |
| 5310 |     +0.3 | 240    | finish       |  |
| 5311 |     -0.3 | 240    | finish       |  |
| 5312 |     -0.1 | 240    | finish       |  |
| 5313 |     +0.3 | 240    | finish       |  |
| 5314 |     +1.1 | 240    | finish       |  |
| 5315 |     -0.2 | 240    | finish       |  |
| 5316 |     +2.7 | 240    | finish       |  |
| 5317 |     +1.3 | 240    | finish       |  |
| 5318 |     +1.5 | 240    | finish       |  |
| 5319 |     +1.7 | 240    | finish       |  |
| 5320 |     -0.5 | 240    | finish       |  |
| 5321 |     -0.2 | 240    | finish       |  |
| 5322 |     +0.0 | 240    | finish       |  |
| 5323 |     +1.7 | 240    | finish       |  |
| 5324 |     +0.1 | 240    | finish       |  |
| 5325 |     -0.3 | 240    | finish       |  |
| 5326 |     +0.3 | 240    | finish       |  |
| 5327 |     +0.2 | 240    | finish       |  |
| 5328 |     -0.1 | 240    | finish       |  |
| 5329 |     +0.4 | 240    | finish       |  |
| 5330 |     +1.2 | 240    | finish       |  |
| 5331 |     +0.0 | 240    | finish       |  |
| 5332 |     +1.7 | 240    | finish       |  |
| 5333 |     +0.9 | 240    | finish       |  |
| 5334 |     +0.0 | 240    | finish       |  |
| 5335 |     -0.1 | 240    | finish       |  |
| 5336 |     +1.3 | 240    | finish       |  |
| 5337 |     +0.1 | 240    | finish       |  |
| 5338 |     -0.1 | 240    | finish       |  |
| 5339 |     -0.0 | 240    | finish       |  |
| 5340 |     -0.2 | 240    | finish       |  |
| 5341 |     +1.6 | 240    | finish       |  |
| 5342 |     +1.5 | 240    | finish       |  |
| 5343 |     +2.6 | 240    | finish       |  |
| 5344 |     +3.1 | 240    | finish       |  |
| 5345 |     -0.1 | 240    | finish       |  |
| 5346 |     +1.0 | 240    | finish       |  |
| 5347 |     +1.3 | 240    | finish       |  |
| 5348 |     +1.3 | 240    | finish       |  |
| 5349 |     +0.2 | 240    | finish       |  |
| 5350 |     +0.3 | 240    | finish       |  |
| 5351 |     -0.2 | 240    | finish       |  |
| 5352 |     +1.4 | 240    | finish       |  |
| 5353 |     +2.5 | 240    | finish       |  |
| 5354 |     -0.5 | 240    | finish       |  |
| 5355 |     +0.3 | 240    | finish       |  |
| 5356 |     +1.0 | 240    | finish       |  |
| 5357 |     -0.2 | 240    | finish       |  |
| 5358 |     +1.5 | 240    | finish       |  |
| 5359 |     -0.3 | 240    | finish       |  |
| 5360 |     +1.0 | 240    | finish       |  |
| 5361 |     +0.1 | 240    | finish       |  |
| 5362 |     +1.0 | 240    | finish       |  |
| 5363 |     +4.4 | 240    | finish       |  |
| 5364 |     +3.9 | 240    | finish       |  |
| 5365 |     +1.0 | 240    | finish       |  |
| 5366 |     +1.5 | 240    | finish       |  |
| 5367 |     +1.4 | 240    | finish       |  |
| 5368 |     +1.9 | 240    | finish       |  |
| 5369 |     -0.1 | 240    | finish       |  |
| 5370 |     +0.1 | 240    | finish       |  |
| 5371 |     +0.2 | 240    | finish       |  |
| 5372 |     +0.0 | 240    | finish       |  |
| 5373 |     -0.3 | 240    | finish       |  |
| 5374 |     -0.4 | 240    | finish       |  |
| 5375 |     -0.2 | 240    | finish       |  |
| 5376 |     +1.7 | 240    | finish       |  |
| 5377 |     +1.0 | 240    | finish       |  |
| 5378 |     +1.4 | 240    | finish       |  |
| 5379 |     +0.1 | 240    | finish       |  |
| 5380 |     +1.6 | 240    | finish       |  |
| 5381 |     +2.7 | 240    | finish       |  |
| 5382 |     -0.3 | 240    | finish       |  |
| 5383 |     -0.3 | 240    | finish       |  |
| 5384 |     -0.4 | 240    | finish       |  |
| 5385 |     -0.1 | 240    | finish       |  |
| 5386 |     +1.5 | 240    | finish       |  |
| 5387 |     +0.1 | 240    | finish       |  |
| 5388 |     -0.2 | 240    | finish       |  |
| 5389 |     +0.1 | 240    | finish       |  |
| 5390 |     +1.4 | 240    | finish       |  |
| 5391 |     +0.3 | 240    | finish       |  |
| 5392 |     -0.1 | 240    | finish       |  |
| 5393 |     -0.1 | 240    | finish       |  |
| 5394 |     -0.1 | 240    | finish       |  |
| 5395 |     -0.2 | 240    | finish       |  |
| 5396 |     +1.9 | 240    | finish       |  |
| 5397 |     +1.3 | 240    | finish       |  |
| 5398 |     +1.0 | 240    | finish       |  |
| 5399 |     -0.4 | 240    | finish       |  |
| 5400 |     +0.0 | 240    | finish       |  |
| 5401 |     +0.5 | 240    | finish       |  |
| 5402 |     -0.1 | 240    | finish       |  |
| 5403 |     -0.1 | 240    | finish       |  |
| 5404 |     +0.3 | 240    | finish       |  |
| 5405 |     +0.0 | 240    | finish       |  |
| 5406 |     +0.3 | 240    | finish       |  |
| 5407 |     +0.1 | 240    | finish       |  |
| 5408 |     +1.6 | 240    | finish       |  |
| 5409 |     -0.1 | 240    | finish       |  |
| 5410 |     +0.3 | 240    | finish       |  |
| 5411 |     +3.0 | 240    | finish       |  |
| 5412 |     +2.1 | 240    | finish       |  |
| 5413 |     +0.1 | 240    | finish       |  |
| 5414 |     -0.2 | 240    | finish       |  |
| 5415 |     +0.4 | 240    | finish       |  |
| 5416 |     +0.8 | 240    | finish       |  |
| 5417 |     +0.1 | 240    | finish       |  |
| 5418 |     +0.2 | 240    | finish       |  |
| 5419 |     -0.4 | 240    | finish       |  |
| 5420 |     +0.1 | 240    | finish       |  |
| 5421 |     -0.0 | 240    | finish       |  |
| 5422 |     +0.0 | 240    | finish       |  |
| 5423 |     -0.2 | 240    | finish       |  |
| 5424 |     +1.0 | 240    | finish       |  |
| 5425 |     +0.1 | 240    | finish       |  |
| 5426 |     +1.5 | 240    | finish       |  |
| 5427 |     +0.7 | 240    | finish       |  |
| 5428 |     +1.0 | 240    | finish       |  |
| 5429 |     +0.8 | 240    | finish       |  |
| 5430 |     +0.3 | 240    | finish       |  |
| 5431 |     -0.1 | 240    | finish       |  |
| 5432 |     +0.4 | 240    | finish       |  |
| 5433 |     +1.0 | 240    | finish       |  |
| 5434 |     +0.2 | 240    | finish       |  |
| 5435 |     +0.1 | 240    | finish       |  |
| 5436 |     +1.1 | 240    | finish       |  |
| 5437 |     -0.4 | 240    | finish       |  |
| 5438 |     +0.2 | 240    | finish       |  |
| 5439 |     -0.1 | 240    | finish       |  |
| 5440 |     +2.5 | 240    | finish       |  |
| 5441 |     -0.0 | 240    | finish       |  |
| 5442 |     -0.2 | 240    | finish       |  |
| 5443 |     +0.6 | 240    | finish       |  |
| 5444 |     +0.4 | 240    | finish       |  |
| 5445 |     +0.2 | 240    | finish       |  |
| 5446 |     +1.6 | 240    | finish       |  |
| 5447 |     +1.8 | 240    | finish       |  |
| 5448 |     +1.6 | 240    | finish       |  |
| 5449 |     +1.2 | 240    | finish       |  |
| 5450 |     -0.0 | 240    | finish       |  |
| 5451 |     +1.7 | 240    | finish       |  |
| 5452 |     +0.1 | 240    | finish       |  |
| 5453 |     +0.5 | 240    | finish       |  |
| 5454 |     +4.0 | 240    | finish       |  |
| 5455 |     +0.2 | 240    | finish       |  |
| 5456 |     +0.4 | 240    | finish       |  |
| 5457 |     +2.6 | 240    | finish       |  |
| 5458 |     +1.1 | 240    | finish       |  |
| 5459 |     -0.1 | 240    | finish       |  |
| 5460 |     +0.3 | 240    | finish       |  |
| 5461 |     +1.3 | 240    | finish       |  |
| 5462 |     +1.1 | 240    | finish       |  |
## Task Metrics

| Metric | Value |
|--------|-------|
| Win/Success Rate | 100.0% |


![Greedy rewards](greedy_rewards.png)


![Reward components](reward_components.png)


![Reward component breakdown](reward_component_breakdown.png)


![Action frequency](action_frequency.png)


![Game-state averages](obs_averages.png)


![Spatial target heatmap](spatial_heatmap.png)


![Outcome breakdown](outcome_breakdown.png)


![Skipped frames](skipped_frames.png)


![Time supply-capped](supply_capped.png)


![Resources available over time](resource_series.png)


![Army count over time](army_count.png)


![Reward trajectory](reward_trajectory.png)
