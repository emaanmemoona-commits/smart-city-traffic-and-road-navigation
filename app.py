import heapq
import math

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st


st.set_page_config(
    page_title="Smart City Route Planner",
    page_icon="🚦",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #f5f7fb;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1760px;
        padding: 1.1rem 1.6rem 1rem;
    }

    [data-testid="stSidebar"] {
        min-width: 17rem;
        max-width: 18rem;
    }

    h1 {
        letter-spacing: -0.035em;
        padding-bottom: 0.1rem;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e6eaf0;
        border-radius: 0.7rem;
        padding: 0.7rem 0.85rem;
    }

    [data-testid="stMetricLabel"] {
        color: #536176;
    }

    @media (max-width: 1200px) {
        .block-container {
            padding: 0.9rem 1rem 0.8rem;
        }

        [data-testid="stSidebar"] {
            min-width: 15rem;
            max-width: 16rem;
        }
    }

    @media (max-width: 850px) {
        .block-container {
            padding: 0.75rem 0.8rem;
        }

        [data-testid="stSidebar"] {
            min-width: 0;
            max-width: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


COORDINATES = {
    "A": (0, 3),
    "B": (2, 5),
    "C": (2, 3),
    "D": (2, 1),
    "E": (4, 5),
    "F": (4, 3),
    "G": (4, 1),
    "H": (6, 5),
    "I": (6, 3),
    "J": (6, 1),
}

ROAD_SPECS = [
    ("A", "B", 2.8, 40),
    ("A", "C", 2, 60),
    ("A", "D", 2.8, 30),
    ("B", "C", 2, 30),
    ("B", "E", 2, 50),
    ("C", "D", 2, 30),
    ("C", "F", 2, 60),
    ("D", "G", 2, 30),
    ("E", "F", 2, 40),
    ("E", "H", 2, 60),
    ("F", "G", 2, 30),
    ("F", "I", 2, 60),
    ("G", "J", 2, 30),
    ("H", "I", 2, 50),
    ("I", "J", 2, 60),
]

ALGORITHMS = ("BFS", "DFS", "UCS", "A*")


def create_city():
    city = {node: [] for node in COORDINATES}

    for start, end, distance, speed_kmh in ROAD_SPECS:
        base_time = distance / speed_kmh * 60
        road = {
            "start": start,
            "end": end,
            "distance": distance,
            "speed_kmh": speed_kmh,
            "base_time": base_time,
            "traffic": 1.0,
            "travel_time": base_time,
            "closed": False,
        }
        city[start].append(road)
        city[end].append(road)

    return city


def all_roads(city):
    return [
        road
        for node, roads in city.items()
        for road in roads
        if road["start"] == node
    ]


def get_neighbor(road, node):
    return road["end"] if road["start"] == node else road["start"]


def road_weight(road, objective):
    return road["distance"] if objective == "distance" else road["travel_time"]


def heuristic(node, goal, city, objective):
    x1, y1 = COORDINATES[node]
    x2, y2 = COORDINATES[goal]
    straight_line_km = math.hypot(x2 - x1, y2 - y1) * 0.99

    if objective == "distance":
        return straight_line_km

    max_speed_kmh = max(road["speed_kmh"] for road in all_roads(city))
    return straight_line_km / max_speed_kmh * 60


def reconstruct_path(parents, goal):
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parents[node]
    return list(reversed(path))


def find_route(city, start, goal, algorithm, objective):
    if start not in city or goal not in city:
        raise ValueError("Choose valid origin and destination intersections.")
    if algorithm not in ALGORITHMS:
        raise ValueError("Choose a supported route-finding algorithm.")
    if objective not in ("distance", "time"):
        raise ValueError("Choose distance or estimated travel time.")

    if algorithm == "BFS":
        queue = [[start]]
        visited = {start}
        expanded = 0

        while queue:
            path = queue.pop(0)
            current = path[-1]
            expanded += 1
            if current == goal:
                return path, expanded

            for road in city[current]:
                if road["closed"]:
                    continue
                neighbor = get_neighbor(road, current)
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])

        return None, expanded

    if algorithm == "DFS":
        stack = [[start]]
        visited = set()
        expanded = 0

        while stack:
            path = stack.pop()
            current = path[-1]
            if current in visited:
                continue

            visited.add(current)
            expanded += 1
            if current == goal:
                return path, expanded

            for road in reversed(city[current]):
                if road["closed"]:
                    continue
                neighbor = get_neighbor(road, current)
                if neighbor not in visited:
                    stack.append(path + [neighbor])

        return None, expanded

    use_heuristic = algorithm == "A*"
    initial_estimate = (
        heuristic(start, goal, city, objective) if use_heuristic else 0
    )
    priority_queue = [(initial_estimate, 0, start)]
    costs = {start: 0}
    parents = {start: None}
    visited = set()
    expanded = 0

    while priority_queue:
        _, current_cost, current = heapq.heappop(priority_queue)
        if current_cost != costs[current] or current in visited:
            continue

        visited.add(current)
        expanded += 1
        if current == goal:
            return reconstruct_path(parents, goal), expanded

        for road in city[current]:
            if road["closed"]:
                continue

            neighbor = get_neighbor(road, current)
            new_cost = current_cost + road_weight(road, objective)
            if new_cost >= costs.get(neighbor, float("inf")):
                continue

            costs[neighbor] = new_cost
            parents[neighbor] = current
            estimate = (
                heuristic(neighbor, goal, city, objective)
                if use_heuristic
                else 0
            )
            heapq.heappush(
                priority_queue,
                (new_cost + estimate, new_cost, neighbor),
            )

    return None, expanded


def route_metrics(city, path):
    if path is None:
        return float("inf"), float("inf")

    total_distance = 0
    total_time = 0
    for start, end in zip(path, path[1:]):
        road = next(
            road
            for road in city[start]
            if get_neighbor(road, start) == end
        )
        total_distance += road["distance"]
        total_time += road["travel_time"]

    return total_distance, total_time


def draw_city(city, route=None):
    graph = nx.Graph()
    graph.add_nodes_from(COORDINATES)
    edge_labels = {}
    closed_edges = []
    open_edges = []

    for road in all_roads(city):
        start, end = road["start"], road["end"]
        graph.add_edge(start, end)
        edge_labels[(start, end)] = (
            f"{road['distance']:g} km | {road['travel_time']:.1f} min"
        )
        (closed_edges if road["closed"] else open_edges).append((start, end))

    fig, ax = plt.subplots(figsize=(9, 5))
    nx.draw_networkx_nodes(
        graph, COORDINATES, node_size=850, node_color="#b9e3f2", ax=ax
    )
    nx.draw_networkx_labels(
        graph, COORDINATES, font_size=11, font_weight="bold", ax=ax
    )
    nx.draw_networkx_edges(
        graph,
        COORDINATES,
        edgelist=open_edges,
        edge_color="#667085",
        width=2,
        ax=ax,
    )
    nx.draw_networkx_edges(
        graph,
        COORDINATES,
        edgelist=closed_edges,
        edge_color="#f79009",
        style="dashed",
        width=2,
        ax=ax,
    )

    if route and len(route) > 1:
        nx.draw_networkx_edges(
            graph,
            COORDINATES,
            edgelist=list(zip(route, route[1:])),
            edge_color="#e5484d",
            width=4,
            ax=ax,
        )

    nx.draw_networkx_edge_labels(
        graph, COORDINATES, edge_labels=edge_labels, font_size=8, ax=ax
    )
    ax.set_title("Fictional road network — distance and estimated time")
    ax.axis("off")
    fig.tight_layout()
    return fig


if "city" not in st.session_state:
    st.session_state.city = create_city()

city = st.session_state.city

st.title("🚦 Smart City Route Planner")
st.caption(
    "Plan routes on a fictional road network. Traffic and travel times are "
    "simulated; no live traffic data is used."
)

with st.sidebar:
    st.header("Plan a route")
    origin = st.selectbox("Origin", list(COORDINATES), index=0)
    destination = st.selectbox("Destination", list(COORDINATES), index=9)
    objective_label = st.selectbox(
        "Optimize for",
        ("Estimated travel time", "Distance"),
    )
    objective = "time" if objective_label == "Estimated travel time" else "distance"
    algorithm = st.selectbox("Algorithm", ALGORITHMS, index=3)

    st.divider()
    st.header("Simulate road conditions")
    road_options = all_roads(city)
    road_labels = [
        f"{road['start']}–{road['end']}" for road in road_options
    ]

    with st.form("traffic_form"):
        traffic_road_label = st.selectbox("Road for traffic change", road_labels)
        traffic_multiplier = st.slider(
            "Traffic multiplier",
            min_value=1.0,
            max_value=5.0,
            value=2.0,
            step=0.5,
            help="Multiplies the road's estimated travel time, not its distance.",
        )
        apply_traffic = st.form_submit_button("Apply traffic")

    if apply_traffic:
        road = road_options[road_labels.index(traffic_road_label)]
        road["traffic"] = traffic_multiplier
        road["travel_time"] = road["base_time"] * traffic_multiplier
        st.success(
            f"{traffic_road_label} travel time set to "
            f"{road['travel_time']:.1f} minutes."
        )

    with st.form("closure_form"):
        closure_road_label = st.selectbox("Road to change", road_labels)
        road_status = st.selectbox("Action", ("Close road", "Reopen road"))
        apply_closure = st.form_submit_button("Update road status")

    if apply_closure:
        road = road_options[road_labels.index(closure_road_label)]
        road["closed"] = road_status == "Close road"
        status = "closed" if road["closed"] else "reopened"
        st.success(f"Road {closure_road_label} {status}.")

    if st.button("Reset traffic and closures", use_container_width=True):
        for road in all_roads(city):
            road["traffic"] = 1.0
            road["travel_time"] = road["base_time"]
            road["closed"] = False
        st.rerun()

try:
    path, expanded = find_route(city, origin, destination, algorithm, objective)
except ValueError as error:
    st.error(str(error))
    path, expanded = None, 0

route_column, map_column = st.columns([0.9, 1.7], gap="medium")

with route_column:
    with st.container(border=True):
        st.subheader(f"{origin} → {destination}")
        if path is None:
            st.warning("No route is available with the current road closures.")
        else:
            distance, travel_time = route_metrics(city, path)
            optimized_value = distance if objective == "distance" else travel_time
            optimized_unit = "km" if objective == "distance" else "min"

            st.caption("RECOMMENDED ROUTE")
            st.markdown("**" + " → ".join(path) + "**")
            metric_columns = st.columns(2)
            metric_columns[0].metric("Distance", f"{distance:.1f} km")
            metric_columns[1].metric("Estimated time", f"{travel_time:.1f} min")
            st.caption(f"{algorithm} expanded {expanded} intersections.")

            if algorithm in ("BFS", "DFS"):
                st.info(
                    f"{algorithm} does not optimize weighted "
                    f"{objective_label.lower()}; the displayed values are "
                    "for the route it found."
                )

with map_column:
    st.pyplot(draw_city(city, path), width="stretch")

with st.expander("Compare all algorithms", expanded=False):
    st.write(f"Routes from **{origin}** to **{destination}**:")
    comparison = []
    for candidate in ALGORITHMS:
        candidate_path, candidate_expanded = find_route(
            city, origin, destination, candidate, objective
        )
        candidate_distance, candidate_time = route_metrics(city, candidate_path)
        comparison.append(
            {
                "Algorithm": candidate,
                "Route": (
                    " → ".join(candidate_path)
                    if candidate_path
                    else "No route"
                ),
                "Distance (km)": (
                    round(candidate_distance, 2)
                    if candidate_path
                    else None
                ),
                "Estimated time (min)": (
                    round(candidate_time, 2) if candidate_path else None
                ),
                "Expanded intersections": candidate_expanded,
            }
        )
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption(
        "BFS finds a route with the fewest road segments. DFS is not guaranteed "
        "to find the least-cost route; UCS and A* optimize the selected measure."
    )

st.divider()
st.caption(
    "Distances and speed limits are fictional estimates for a course project. "
    "Traffic multipliers and closures are user-simulated."
)
