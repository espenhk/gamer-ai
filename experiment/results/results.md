# Experiment: long_dqn_mtb

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-01 21:06:20
- **End:** 2027-01-01 21:20:55
- **Total runtime:** 14m 34.6s

| Phase | Duration |
|-------|----------|
| Greedy | 14m 23.6s |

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

Best reward: **+4.2**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
| 4685 |     +0.2 | 240    | finish       |  |
| 4686 |     -0.1 | 240    | finish       |  |
| 4687 |     -0.0 | 240    | finish       |  |
| 4688 |     -0.1 | 240    | finish       |  |
| 4689 |     -0.4 | 240    | finish       |  |
| 4690 |     +1.3 | 240    | finish       |  |
| 4691 |     +1.4 | 240    | finish       |  |
| 4692 |     -0.2 | 240    | finish       |  |
| 4693 |     -0.0 | 240    | finish       |  |
| 4694 |     +0.3 | 240    | finish       |  |
| 4695 |     +0.3 | 240    | finish       |  |
| 4696 |     +1.6 | 240    | finish       |  |
| 4697 |     +2.0 | 240    | finish       |  |
| 4698 |     -0.2 | 240    | finish       |  |
| 4699 |     +0.2 | 240    | finish       |  |
| 4700 |     -0.1 | 240    | finish       |  |
| 4701 |     +0.3 | 240    | finish       |  |
| 4702 |     +2.4 | 240    | finish       |  |
| 4703 |     +0.0 | 240    | finish       |  |
| 4704 |     +1.2 | 240    | finish       |  |
| 4705 |     +3.4 | 240    | finish       |  |
| 4706 |     +0.2 | 240    | finish       |  |
| 4707 |     +1.4 | 240    | finish       |  |
| 4708 |     +0.8 | 240    | finish       |  |
| 4709 |     +0.1 | 240    | finish       |  |
| 4710 |     +1.4 | 240    | finish       |  |
| 4711 |     +0.6 | 240    | finish       |  |
| 4712 |     +0.3 | 240    | finish       |  |
| 4713 |     -0.1 | 240    | finish       |  |
| 4714 |     +0.9 | 240    | finish       |  |
| 4715 |     -0.0 | 240    | finish       |  |
| 4716 |     +1.8 | 240    | finish       |  |
| 4717 |     -0.4 | 240    | finish       |  |
| 4718 |     +0.3 | 240    | finish       |  |
| 4719 |     +0.1 | 240    | finish       |  |
| 4720 |     +2.3 | 240    | finish       |  |
| 4721 |     +3.7 | 240    | finish       |  |
| 4722 |     +0.3 | 240    | finish       |  |
| 4723 |     +2.6 | 240    | finish       |  |
| 4724 |     +4.0 | 240    | finish       |  |
| 4725 |     -0.3 | 240    | finish       |  |
| 4726 |     -0.2 | 240    | finish       |  |
| 4727 |     +0.2 | 240    | finish       |  |
| 4728 |     -0.2 | 240    | finish       |  |
| 4729 |     +2.9 | 240    | finish       |  |
| 4730 |     +1.3 | 240    | finish       |  |
| 4731 |     +0.1 | 240    | finish       |  |
| 4732 |     +2.7 | 240    | finish       |  |
| 4733 |     -0.2 | 240    | finish       |  |
| 4734 |     -0.2 | 240    | finish       |  |
| 4735 |     -0.5 | 240    | finish       |  |
| 4736 |     +1.6 | 240    | finish       |  |
| 4737 |     -0.4 | 240    | finish       |  |
| 4738 |     +2.5 | 240    | finish       |  |
| 4739 |     +1.5 | 240    | finish       |  |
| 4740 |     +0.4 | 240    | finish       |  |
| 4741 |     +1.0 | 240    | finish       |  |
| 4742 |     +1.1 | 240    | finish       |  |
| 4743 |     +2.6 | 240    | finish       |  |
| 4744 |     +0.0 | 240    | finish       |  |
| 4745 |     +4.1 | 240    | finish       |  |
| 4746 |     +1.0 | 240    | finish       |  |
| 4747 |     +0.1 | 240    | finish       |  |
| 4748 |     +1.2 | 240    | finish       |  |
| 4749 |     +1.3 | 240    | finish       |  |
| 4750 |     -0.5 | 240    | finish       |  |
| 4751 |     +0.3 | 240    | finish       |  |
| 4752 |     +0.0 | 240    | finish       |  |
| 4753 |     +1.6 | 240    | finish       |  |
| 4754 |     -0.3 | 240    | finish       |  |
| 4755 |     -0.3 | 240    | finish       |  |
| 4756 |     -0.4 | 240    | finish       |  |
| 4757 |     +0.0 | 240    | finish       |  |
| 4758 |     +0.1 | 240    | finish       |  |
| 4759 |     +1.3 | 240    | finish       |  |
| 4760 |     +1.6 | 240    | finish       |  |
| 4761 |     +1.3 | 240    | finish       |  |
| 4762 |     +2.4 | 240    | finish       |  |
| 4763 |     +1.6 | 240    | finish       |  |
| 4764 |     +1.6 | 240    | finish       |  |
| 4765 |     +1.0 | 240    | finish       |  |
| 4766 |     -0.2 | 240    | finish       |  |
| 4767 |     +1.7 | 240    | finish       |  |
| 4768 |     +1.3 | 240    | finish       |  |
| 4769 |     +0.1 | 240    | finish       |  |
| 4770 |     +1.9 | 240    | finish       |  |
| 4771 |     +1.4 | 240    | finish       |  |
| 4772 |     +1.7 | 240    | finish       |  |
| 4773 |     +1.3 | 240    | finish       |  |
| 4774 |     -0.2 | 240    | finish       |  |
| 4775 |     +1.1 | 240    | finish       |  |
| 4776 |     +1.4 | 240    | finish       |  |
| 4777 |     +1.6 | 240    | finish       |  |
| 4778 |     +1.7 | 240    | finish       |  |
| 4779 |     +3.9 | 240    | finish       |  |
| 4780 |     +0.0 | 240    | finish       |  |
| 4781 |     -0.3 | 240    | finish       |  |
| 4782 |     +1.5 | 240    | finish       |  |
| 4783 |     +1.7 | 240    | finish       |  |
| 4784 |     +1.3 | 240    | finish       |  |
| 4785 |     -0.2 | 240    | finish       |  |
| 4786 |     -0.1 | 240    | finish       |  |
| 4787 |     +1.5 | 240    | finish       |  |
| 4788 |     +1.4 | 240    | finish       |  |
| 4789 |     -0.1 | 240    | finish       |  |
| 4790 |     +0.3 | 240    | finish       |  |
| 4791 |     +1.5 | 240    | finish       |  |
| 4792 |     -0.1 | 240    | finish       |  |
| 4793 |     -0.0 | 240    | finish       |  |
| 4794 |     +0.4 | 240    | finish       |  |
| 4795 |     +2.5 | 240    | finish       |  |
| 4796 |     -0.0 | 240    | finish       |  |
| 4797 |     +2.9 | 240    | finish       |  |
| 4798 |     +1.9 | 240    | finish       |  |
| 4799 |     +1.3 | 240    | finish       |  |
| 4800 |     +1.6 | 240    | finish       |  |
| 4801 |     -0.6 | 240    | finish       |  |
| 4802 |     +1.2 | 240    | finish       |  |
| 4803 |     +1.1 | 240    | finish       |  |
| 4804 |     -0.2 | 240    | finish       |  |
| 4805 |     +0.1 | 240    | finish       |  |
| 4806 |     +0.0 | 240    | finish       |  |
| 4807 |     +0.1 | 240    | finish       |  |
| 4808 |     +0.4 | 240    | finish       |  |
| 4809 |     -0.1 | 240    | finish       |  |
| 4810 |     +0.1 | 240    | finish       |  |
| 4811 |     -0.3 | 240    | finish       |  |
| 4812 |     -0.5 | 240    | finish       |  |
| 4813 |     -0.2 | 240    | finish       |  |
| 4814 |     +2.4 | 240    | finish       |  |
| 4815 |     -0.2 | 240    | finish       |  |
| 4816 |     +3.2 | 240    | finish       |  |
| 4817 |     -0.2 | 240    | finish       |  |
| 4818 |     +1.8 | 240    | finish       |  |
| 4819 |     +0.1 | 240    | finish       |  |
| 4820 |     +1.4 | 240    | finish       |  |
| 4821 |     +1.0 | 240    | finish       |  |
| 4822 |     +1.0 | 240    | finish       |  |
| 4823 |     +1.9 | 240    | finish       |  |
| 4824 |     +1.1 | 240    | finish       |  |
| 4825 |     +3.0 | 240    | finish       |  |
| 4826 |     +1.6 | 240    | finish       |  |
| 4827 |     +1.4 | 240    | finish       |  |
| 4828 |     +1.6 | 240    | finish       |  |
| 4829 |     +1.0 | 240    | finish       |  |
| 4830 |     -0.3 | 240    | finish       |  |
| 4831 |     -0.1 | 240    | finish       |  |
| 4832 |     -0.3 | 240    | finish       |  |
| 4833 |     +0.3 | 240    | finish       |  |
| 4834 |     +1.9 | 240    | finish       |  |
| 4835 |     +0.9 | 240    | finish       |  |
| 4836 |     -0.2 | 240    | finish       |  |
| 4837 |     +0.5 | 240    | finish       |  |
| 4838 |     +1.1 | 240    | finish       |  |
| 4839 |     -0.1 | 240    | finish       |  |
| 4840 |     +2.7 | 240    | finish       |  |
| 4841 |     +0.3 | 240    | finish       |  |
| 4842 |     +1.4 | 240    | finish       |  |
| 4843 |     +0.2 | 240    | finish       |  |
| 4844 |     +0.1 | 240    | finish       |  |
| 4845 |     +1.2 | 240    | finish       |  |
| 4846 |     +1.6 | 240    | finish       |  |
| 4847 |     +0.2 | 240    | finish       |  |
| 4848 |     +1.4 | 240    | finish       |  |
| 4849 |     +1.5 | 240    | finish       |  |
| 4850 |     +0.0 | 240    | finish       |  |
| 4851 |     +2.5 | 240    | finish       |  |
| 4852 |     -0.2 | 240    | finish       |  |
| 4853 |     -0.4 | 240    | finish       |  |
| 4854 |     -0.1 | 240    | finish       |  |
| 4855 |     -0.0 | 240    | finish       |  |
| 4856 |     +0.0 | 240    | finish       |  |
| 4857 |     +0.8 | 240    | finish       |  |
| 4858 |     +0.3 | 240    | finish       |  |
| 4859 |     +2.9 | 240    | finish       |  |
| 4860 |     +0.1 | 240    | finish       |  |
| 4861 |     -0.3 | 240    | finish       |  |
| 4862 |     +3.2 | 240    | finish       |  |
| 4863 |     +1.2 | 240    | finish       |  |
| 4864 |     -0.3 | 240    | finish       |  |
| 4865 |     -0.3 | 240    | finish       |  |
| 4866 |     +0.3 | 240    | finish       |  |
| 4867 |     +3.8 | 240    | finish       |  |
| 4868 |     +0.1 | 240    | finish       |  |
| 4869 |     +2.5 | 240    | finish       |  |
| 4870 |     +3.3 | 240    | finish       |  |
| 4871 |     +0.4 | 240    | finish       |  |
| 4872 |     +0.2 | 240    | finish       |  |
| 4873 |     +1.5 | 240    | finish       |  |
| 4874 |     +0.1 | 240    | finish       |  |
| 4875 |     +0.0 | 240    | finish       |  |
| 4876 |     +2.8 | 240    | finish       |  |
| 4877 |     +2.2 | 240    | finish       |  |
| 4878 |     +1.8 | 240    | finish       |  |
| 4879 |     +1.3 | 240    | finish       |  |
| 4880 |     +0.2 | 240    | finish       |  |
| 4881 |     +1.1 | 240    | finish       |  |
| 4882 |     +1.0 | 240    | finish       |  |
| 4883 |     +2.5 | 240    | finish       |  |
| 4884 |     +3.6 | 240    | finish       |  |
| 4885 |     +0.4 | 240    | finish       |  |
| 4886 |     +3.4 | 240    | finish       |  |
| 4887 |     -0.0 | 240    | finish       |  |
| 4888 |     +1.1 | 240    | finish       |  |
| 4889 |     -0.3 | 240    | finish       |  |
| 4890 |     +1.5 | 240    | finish       |  |
| 4891 |     -0.3 | 240    | finish       |  |
| 4892 |     +0.3 | 240    | finish       |  |
| 4893 |     +0.0 | 240    | finish       |  |
| 4894 |     -0.0 | 240    | finish       |  |
| 4895 |     +1.6 | 240    | finish       |  |
| 4896 |     +0.0 | 240    | finish       |  |
| 4897 |     +1.2 | 240    | finish       |  |
| 4898 |     +2.1 | 240    | finish       |  |
| 4899 |     +1.4 | 240    | finish       |  |
| 4900 |     +0.1 | 240    | finish       |  |
| 4901 |     -0.0 | 240    | finish       |  |
| 4902 |     +0.0 | 240    | finish       |  |
| 4903 |     +1.6 | 240    | finish       |  |
| 4904 |     +2.9 | 240    | finish       |  |
| 4905 |     -0.1 | 240    | finish       |  |
| 4906 |     +0.8 | 240    | finish       |  |
| 4907 |     +1.7 | 240    | finish       |  |
| 4908 |     -0.1 | 240    | finish       |  |
| 4909 |     +1.2 | 240    | finish       |  |
| 4910 |     +1.4 | 240    | finish       |  |
| 4911 |     -0.1 | 240    | finish       |  |
| 4912 |     +1.6 | 240    | finish       |  |
| 4913 |     +1.7 | 240    | finish       |  |
| 4914 |     -0.4 | 240    | finish       |  |
| 4915 |     +1.1 | 240    | finish       |  |
| 4916 |     -0.2 | 240    | finish       |  |
| 4917 |     +1.6 | 240    | finish       |  |
| 4918 |     +1.1 | 240    | finish       |  |
| 4919 |     -0.0 | 240    | finish       |  |
| 4920 |     -0.1 | 240    | finish       |  |
| 4921 |     +0.1 | 240    | finish       |  |
| 4922 |     -0.2 | 240    | finish       |  |
| 4923 |     -0.0 | 240    | finish       |  |
| 4924 |     +0.2 | 240    | finish       |  |
| 4925 |     +1.4 | 240    | finish       |  |
| 4926 |     +0.1 | 240    | finish       |  |
| 4927 |     +0.2 | 240    | finish       |  |
| 4928 |     +0.3 | 240    | finish       |  |
| 4929 |     +1.0 | 240    | finish       |  |
| 4930 |     -0.2 | 240    | finish       |  |
| 4931 |     -0.0 | 240    | finish       |  |
| 4932 |     -0.3 | 240    | finish       |  |
| 4933 |     +0.0 | 240    | finish       |  |
| 4934 |     +0.0 | 240    | finish       |  |
| 4935 |     +0.7 | 240    | finish       |  |
| 4936 |     -0.1 | 240    | finish       |  |
| 4937 |     +0.5 | 240    | finish       |  |
| 4938 |     -0.3 | 240    | finish       |  |
| 4939 |     +1.3 | 240    | finish       |  |
| 4940 |     +1.6 | 240    | finish       |  |
| 4941 |     +0.2 | 240    | finish       |  |
| 4942 |     +0.3 | 240    | finish       |  |
| 4943 |     +1.7 | 240    | finish       |  |
| 4944 |     +1.9 | 240    | finish       |  |
| 4945 |     +1.8 | 240    | finish       |  |
| 4946 |     +1.3 | 240    | finish       |  |
| 4947 |     -0.1 | 240    | finish       |  |
| 4948 |     +0.2 | 240    | finish       |  |
| 4949 |     +4.2 | 240    | finish       |  |
| 4950 |     -0.0 | 240    | finish       |  |
| 4951 |     +0.2 | 240    | finish       |  |
| 4952 |     -0.6 | 240    | finish       |  |
| 4953 |     +1.4 | 240    | finish       |  |
| 4954 |     +3.2 | 240    | finish       |  |
| 4955 |     -0.2 | 240    | finish       |  |
| 4956 |     -0.1 | 240    | finish       |  |
| 4957 |     +0.7 | 240    | finish       |  |
| 4958 |     +1.4 | 240    | finish       |  |
| 4959 |     -0.0 | 240    | finish       |  |
| 4960 |     +0.0 | 240    | finish       |  |
| 4961 |     +1.6 | 240    | finish       |  |
| 4962 |     +3.2 | 240    | finish       |  |
| 4963 |     +2.8 | 240    | finish       |  |
| 4964 |     +0.1 | 240    | finish       |  |
| 4965 |     -0.5 | 240    | finish       |  |
| 4966 |     +1.4 | 240    | finish       |  |
| 4967 |     +1.8 | 240    | finish       |  |
| 4968 |     +0.8 | 240    | finish       |  |
| 4969 |     +1.2 | 240    | finish       |  |
| 4970 |     +0.3 | 240    | finish       |  |
| 4971 |     +0.5 | 240    | finish       |  |
| 4972 |     +1.3 | 240    | finish       |  |
| 4973 |     +1.4 | 240    | finish       |  |
| 4974 |     -0.5 | 240    | finish       |  |
| 4975 |     +0.1 | 240    | finish       |  |
| 4976 |     +0.2 | 240    | finish       |  |
| 4977 |     -0.5 | 240    | finish       |  |
| 4978 |     -0.2 | 240    | finish       |  |
| 4979 |     +0.5 | 240    | finish       |  |
| 4980 |     -0.1 | 240    | finish       |  |
| 4981 |     +3.0 | 240    | finish       |  |
| 4982 |     +0.3 | 240    | finish       |  |
| 4983 |     +1.0 | 240    | finish       |  |
| 4984 |     +2.5 | 240    | finish       |  |
| 4985 |     -0.1 | 240    | finish       |  |
| 4986 |     -0.0 | 240    | finish       |  |
| 4987 |     +0.4 | 240    | finish       |  |
| 4988 |     +1.6 | 240    | finish       |  |
| 4989 |     -0.1 | 240    | finish       |  |
| 4990 |     +0.1 | 240    | finish       |  |
| 4991 |     -0.3 | 240    | finish       |  |
| 4992 |     +0.4 | 240    | finish       |  |
| 4993 |     +1.1 | 240    | finish       |  |
| 4994 |     +1.4 | 240    | finish       |  |
| 4995 |     -0.0 | 240    | finish       |  |
| 4996 |     +0.7 | 240    | finish       |  |
| 4997 |     -0.2 | 240    | finish       |  |
| 4998 |     +1.6 | 240    | finish       |  |
| 4999 |     +0.5 | 240    | finish       |  |
| 5000 |     +1.4 | 240    | finish       |  |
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
