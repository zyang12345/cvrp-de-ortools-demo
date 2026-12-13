from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def create_data_model():
    """构造 CVRP 数据：配送中心 + 10 个客户，3 辆车，每车容量 15"""
    data = {}
    # 坐标，用于画图 + 生成距离矩阵
    coords = np.array([
        [0, 0],   # 0: depot 仓库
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
    data["coords"] = coords
    n = len(coords)
    dist_mat = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            d = int(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]))
            dist_mat[i, j] = d
    data["distance_matrix"] = dist_mat
    # 每个点需求：仓库需求为 0
    data["demands"] = [0, 3, 2, 4, 1, 2, 3, 2, 1, 3, 2]
    data["vehicle_capacities"] = [15, 15, 15]
    data["num_vehicles"] = 3
    data["depot"] = 0
    return data


def print_solution(data, manager, routing, solution):
    """打印路线、里程、负载"""
    total_distance = 0
    total_load = 0
    for vehicle_id in range(data["num_vehicles"]):
        if not routing.IsVehicleUsed(solution, vehicle_id):
            continue
        index = routing.Start(vehicle_id)
        plan_output = f"车辆 {vehicle_id} 路线：\n"
        route_distance = 0
        route_load = 0
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            route_load += data["demands"][node_index]
            plan_output += f" {node_index} (负载:{route_load}) -> "
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_distance += routing.GetArcCostForVehicle(previous_index, index, vehicle_id)
        plan_output += f"{manager.IndexToNode(index)}"
        print(plan_output)
        print(f"该车辆里程：{route_distance}")
        total_distance += route_distance
        total_load += route_load
    print(f"\n总里程：{total_distance}")


def plot_routes(data, manager, routing, solution):
    """可视化路线，保存图片放进报告"""
    coords = data["coords"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    plt.figure(figsize=(6, 6))
    plt.scatter(coords[:, 0], coords[:, 1], c="k")
    plt.scatter(coords[0, 0], coords[0, 1], c="red", s=100, label="Depot")
    for vehicle_id in range(data["num_vehicles"]):
        if not routing.IsVehicleUsed(solution, vehicle_id):
            continue
        index = routing.Start(vehicle_id)
        path = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            path.append(node)
            index = solution.Value(routing.NextVar(index))
        node = manager.IndexToNode(index)
        path.append(node)
        xs = coords[path, 0]
        ys = coords[path, 1]
        plt.plot(xs, ys, c=colors[vehicle_id], marker="o", label=f"Veh {vehicle_id}")
    plt.legend()
    plt.axis("equal")
    plt.title("CVRP 规划路线")
    plt.savefig("cvrp_route.png", dpi=300)
    plt.show()


def main():
    data = create_data_model()
    manager = pywrapcp.RoutingIndexManager(
        len(data["distance_matrix"]), data["num_vehicles"], data["depot"]
    )
    routing = pywrapcp.RoutingModel(manager)

    # 距离回调
    def distance_callback(from_idx, to_idx):
        f = manager.IndexToNode(from_idx)
        t = manager.IndexToNode(to_idx)
        return data["distance_matrix"][f][t]
    dist_cb_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(dist_cb_idx)

    # 容量约束
    def demand_callback(from_idx):
        n = manager.IndexToNode(from_idx)
        return data["demands"][n]
    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,
        data["vehicle_capacities"],
        True,
        "Capacity"
    )

    # 启发式搜索策略
    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.seconds = 3
    solution = routing.SolveWithParameters(search_params)

    if solution:
        print_solution(data, manager, routing, solution)
        plot_routes(data, manager, routing, solution)
    else:
        print("没有找到可行解")


if __name__ == "__main__":
    main()
