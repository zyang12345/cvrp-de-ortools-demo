import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 和 ortools 完全一致的数据 ==========
def create_data_model():
    coords = np.array([
        [0, 0],   # 0 depot
        [2, 3],
        [4, 1],
        [5, 5],
        [1, 6],
        [7, 2],
        [6, 7],
        [3, 8],
        [8, 6],
        [9, 3],
        [2, 9]
    ])
    n = len(coords)
    dist_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            dist_mat[i, j] = np.hypot(coords[i,0]-coords[j,0], coords[i,1]-coords[j,1])
    data = {
        "coords": coords,
        "distance_matrix": dist_mat,
        "demands": [0, 3, 2, 4, 1, 2, 3, 2, 1, 3, 2],
        "vehicle_capacities": [15, 15, 15],
        "num_vehicles": 3,
        "depot": 0
    }
    return data

data = create_data_model()
dist_mat = data["distance_matrix"]
demands = data["demands"]
cap_list = data["vehicle_capacities"]
K = data["num_vehicles"]
customer_ids = list(range(1, len(demands)))  # 客户：1~10
n_cust = len(customer_ids)

# 排列解码：把一条客户排列切分成 K 条路线，校验容量
def decode_permutation(perm):
    """perm: 客户排列 [1,5,3,...]
    返回：routes [[0,...0], ...], total_dist, penalty
    """
    routes = [[] for _ in range(K)]
    load = np.zeros(K)
    idx = 0
    penalty = 0.0
    for cust in perm:
        placed = False
        for vid in range(K):
            if load[vid] + demands[cust] <= cap_list[vid]:
                routes[vid].append(cust)
                load[vid] += demands[cust]
                placed = True
                break
        if not placed:
            penalty += 1e6  # 放不下，大惩罚
    # 计算每一条路线距离：0 -> 序列 -> 0
    total_d = 0.0
    for r in routes:
        if len(r) == 0:
            continue
        prev = 0
        for node in r:
            total_d += dist_mat[prev, node]
            prev = node
        total_d += dist_mat[prev, 0]
    return routes, total_d, penalty

def obj_func(perm):
    _, d, p = decode_permutation(perm)
    return d + p

# 排列 DE：使用简单的基于排序的差分进化（置换版 DE）
def permutation_de(pop_size=40, max_iter=200, F=0.6, CR=0.7):
    # 初始化种群：每个个体是客户的随机排列
    pop = []
    for _ in range(pop_size):
        p = customer_ids.copy()
        np.random.shuffle(p)
        pop.append(p)
    pop = np.array(pop, dtype=int)
    best_idx = np.argmin([obj_func(ind) for ind in pop])
    best = pop[best_idx].copy()
    best_fit = obj_func(best)
    fit_history = []

    for it in range(max_iter):
        for i in range(pop_size):
            # 选三个互不相同个体
            candidates = list(range(pop_size))
            candidates.remove(i)
            a, b, c = np.random.choice(candidates, size=3, replace=False)
            x_a, x_b, x_c = pop[a], pop[b], pop[c]

            # 置换 DE 变异：顺序交叉思路简化实现
            trial = pop[i].copy()
            for j in range(n_cust):
                if np.random.rand() < CR:
                    trial[j] = x_b[j]
            # 修复：保证是排列（简单去重+补缺失）
            seen = set()
            missing = []
            fixed = []
            for v in trial:
                if v not in seen:
                    seen.add(v)
                    fixed.append(v)
                else:
                    missing.append(v)
            need = [u for u in customer_ids if u not in seen]
            fixed += need

            f_trial = obj_func(fixed)
            f_xi = obj_func(pop[i])
            if f_trial < f_xi:
                pop[i] = fixed
                if f_trial < best_fit:
                    best_fit = f_trial
                    best = fixed.copy()
        fit_history.append(best_fit)
        if (it+1) % 20 == 0:
            print(f"Iter {it+1:3d} | best obj: {best_fit:.2f}")
    return best, best_fit, fit_history

def plot_de_result(data, perm, fit_hist):
    routes, total_d, _ = decode_permutation(perm)
    coords = data["coords"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.scatter(coords[:,0], coords[:,1], c="k")
    plt.scatter(coords[0,0], coords[0,1], c="red", s=100, label="Depot")
    for vid, r in enumerate(routes):
        if len(r) == 0:
            continue
        path = [0] + r + [0]
        xs = coords[path,0]
        ys = coords[path,1]
        plt.plot(xs, ys, c=colors[vid], marker="o", label=f"Veh {vid}")
    plt.legend()
    plt.title("DE-CVRP 路线")
    plt.axis("equal")

    plt.subplot(1,2,2)
    plt.plot(fit_hist)
    plt.xlabel("Iteration")
    plt.ylabel("Objective (distance + penalty)")
    plt.title("DE 收敛曲线")
    plt.tight_layout()
    plt.savefig("de_cvrp_result.png", dpi=300)
    plt.show()
    return routes, total_d

if __name__ == "__main__":
    best_perm, best_f, hist = permutation_de(pop_size=40, max_iter=200)
    routes, total_dist = plot_de_result(data, best_perm, hist)
    print("DE 得到路线：")
    for vid, r in enumerate(routes):
        print(f"Vehicle {vid}: depot -> {r} -> depot")
    print(f"DE 总距离：{total_dist:.2f}")
