import gymnasium as gym

# CartPole環境を作成
env = gym.make("CartPole-v1", render_mode="human")

# 環境を初期化
state, info = env.reset()

print("Initial State:", state)

# ランダムに10回行動
for i in range(10):

    action = env.action_space.sample()

    state, reward, terminated, truncated, info = env.step(action)

    print(f"Step: {i + 1}")
    print(f"State: {state}")
    print(f"Reward: {reward}")

    if terminated or truncated:
        print("Episode finished!")
        state, info = env.reset()

env.close()