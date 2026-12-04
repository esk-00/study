
import numpy as np
import random


# ========================================
# 1. Environment（環境）
# ========================================

# 0: 通路
# 1: 壁
# 2: ゴール

maze = np.array([
    [0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 2],
])

start = (0, 0)
goal = (4, 4)

# 行動定義
# 0: 上 1: 下 2: 左 3: 右

actions = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
}


# ========================================
# 2. Agent（移動処理）
# ========================================

def move_agent(position, action):

    row, col = position
    dr, dc = actions[action]

    next_row = row + dr
    next_col = col + dc

    # 範囲外チェック
    if not (0 <= next_row < 5 and 0 <= next_col < 5):
        return position

    # 壁チェック
    if maze[next_row, next_col] == 1:
        return position

    return (next_row, next_col)


# ========================================
# 3. Reward（報酬）
# ========================================

def get_reward(position):

    if position == goal:
        return 10

    return -1


# ========================================
# 4. State（状態管理）
# ========================================

def get_state(position):

    row, col = position

    return row * 5 + col


# ========================================
# 5. Q-Table（行動価値テーブル）
# ========================================

# 25状態 × 4行動
q_table = np.zeros((25, 4))


# ========================================
# 6. Q-Learning（学習パラメータ）
# ========================================

alpha = 0.1
gamma = 0.9
epsilon = 0.2


# ========================================
# 7. Q値の更新
# ========================================

def update_q_table(state, action, reward, next_state):

    current_q = q_table[state, action]

    max_next_q = np.max(q_table[next_state])

    new_q = current_q + alpha * (
        reward + gamma * max_next_q - current_q
    )

    q_table[state, action] = new_q

    return new_q


# ========================================
# 8. 行動選択（ε-greedy）
# ========================================

def choose_action(state):

    # Exploration：探索
    if random.random() < epsilon:
        return random.randint(0, 3)

    # Exploitation：活用
    return int(np.argmax(q_table[state]))


# ========================================
# 9. 動作確認
# ========================================

if __name__ == "__main__":

    print("=== Environment ===")
    print(maze)

    print("\n=== Agent Test ===")

    position = start

    print("Start:", position)

    position = move_agent(position, 3)
    print("Move Right:", position)

    position = move_agent(position, 1)
    print("Move Down:", position)

    print("\n=== State Test ===")
    print("State:", get_state(position))

    print("\n=== Q-Table ===")
    print(q_table)
    print("Shape:", q_table.shape)

    print("\n=== Action Selection ===")
    state = get_state(start)
    action = choose_action(state)

    print("Selected Action:", action)

    print("\n=== Q-Learning Test ===")

    q_table[1] = [5, 10, 15, 20]

    result = update_q_table(
        state=0,
        action=3,
        reward=10,
        next_state=1
    )

    print("Updated Q Value:", result)


# =========================
# Training
# =========================

def train(episodes=1000, max_steps=100):

    for episode in range(episodes):

        position = start

        for step in range(max_steps):

            # 現在の状態
            state = get_state(position)

            # 行動を選択
            action = choose_action(state)

            # 移動
            next_position = move_agent(position, action)

            # 報酬
            reward = get_reward(next_position)

            # 次の状態
            next_state = get_state(next_position)

            # ゴール判定
            done = next_position == goal

            # Qテーブル更新
            update_q_table(
                state,
                action,
                reward,
                next_state
            )

            # 位置を更新
            position = next_position

            if done:
                break

    print("Training completed!")

print("\n=== Training ===")
train(episodes=1000)

print("\n=== Training Results ===")
print(q_table)