# New Scenarios made to improve the paper

## Scenario 4: The whole forecast

Scenario 4 loads the forecaster and observes all eight predicted powers, divided by maximum cluster power. It uses the scenario-1 profile to fit the forecaster, just like scenario 3 does. Indoor temperatures remain separate for each house in every scenario.

## Revised reward experiments

This isn't a new scenario because every scenario could use that. This new reward function uses the mean temperature reward `1 - 0.2*(T-21)^2 - 4*max(abs(T-21)-0.5, 0)^2` across houses. The small squared error inside 20.5–21.5 °C keeps a preference for 21 °C; outside that band, the extra squared penalty can make the reward negative. The power penalty is unchanged. We found that the reward shape for former scenarios was not ideal.
