# node_graph: the node / architecture diagram of whatever is RUNNING right now (robot + laptop), straight from ROS.
# No GUI needed, so it works over ssh on the robot. Run it while the demo nodes are up:
#   ros2 run pill_bottle_nodes node_graph                 -> ~/pill_tests/node_graph_<time>.html / .dot / .md
#   ros2 run pill_bottle_nodes node_graph --all           also the ROS internals (/rosout, parameter services, tf)
# Open the .html in a browser (it draws the diagram with Mermaid, so the computer needs internet; the .md has the
# same lists in plain text). With graphviz installed (`dot -V`), it also writes a .png:
#   dot -Tpng node_graph_<time>.dot -o node_graph.png
# Copy it off the robot:  scp hello-robot@<robot-ip>:~/pill_tests/node_graph_*.html .   (or the flash drive)
import argparse
import os
import shutil
import subprocess
import time

HIDE_TOPICS = ("/rosout", "/parameter_events", "/tf_static", "/clock")
HIDE_NODE_PREFIX = ("/_ros2cli", "/launch_ros", "/transform_listener_impl", "/ros2cli")
ROBOT_HINT = ("stretch_driver", "motion_node", "gripper_camera", "camera", "camera_throttle", "synchronized",
              "look_server", "grasp_server", "grasp_planner", "navigator", "rplidar", "robot_state_publisher",
              "joint_state")


def collect(node, show_all=False):
    """{node_name: {"pub": [(topic, type)], "sub": [...], "srv": [...], "act_srv": [...], "act_cli": [...]}}"""
    from rclpy.action import graph as agraph
    out = {}
    for name, ns in node.get_node_names_and_namespaces():
        full = (ns.rstrip("/") + "/" + name) if ns != "/" else "/" + name
        if not show_all and (full.startswith(HIDE_NODE_PREFIX) or name.startswith("_")):
            continue
        try:
            pubs = node.get_publisher_names_and_types_by_node(name, ns)
            subs = node.get_subscriber_names_and_types_by_node(name, ns)
            srvs = node.get_service_names_and_types_by_node(name, ns)
            a_s = agraph.get_action_server_names_and_types_by_node(node, name, ns)
            a_c = agraph.get_action_client_names_and_types_by_node(node, name, ns)
        except Exception:
            continue

        def keep(lst, kind):
            res = []
            for t, types in lst:
                if not show_all:
                    if t in HIDE_TOPICS or "/_action/" in t:
                        continue
                    if kind == "srv" and any(t.endswith(x) for x in ("parameters", "_parameters", "parameter_types",
                                                                     "parameter_events", "type_description")):
                        continue
                    if t in ("/tf",) and kind == "sub":
                        continue
                res.append((t, types[0] if types else ""))
            return res
        out[full] = {"pub": keep(pubs, "pub"), "sub": keep(subs, "sub"), "srv": keep(srvs, "srv"),
                     "act_srv": keep(a_s, "act"), "act_cli": keep(a_c, "act")}
    return out


def where(name):
    n = name.lower()
    return "robot" if any(h in n for h in ROBOT_HINT) else "laptop / other"


def _id(s):
    return "n_" + "".join(ch if ch.isalnum() else "_" for ch in s)


def edges(graph):
    """[(from_node, to_node, label, kind)] for topics (pub -> sub), services and actions (client -> server)."""
    pubs, subs = {}, {}
    for n, g in graph.items():
        for t, _ in g["pub"]:
            pubs.setdefault(t, []).append(n)
        for t, _ in g["sub"]:
            subs.setdefault(t, []).append(n)
    out = []
    for t, ps in pubs.items():
        for p in ps:
            for s in subs.get(t, []):
                if p != s:
                    out.append((p, s, t, "topic"))
    for n, g in graph.items():
        for a, _ in g["act_cli"]:
            for m, h in graph.items():
                if m != n and any(a == x for x, _ in h["act_srv"]):
                    out.append((n, m, a, "action"))
    return out


def to_dot(graph):
    lines = ["digraph ros {", "  rankdir=LR; node [shape=box, style=rounded];"]
    for side in ("robot", "laptop / other"):
        lines.append(f'  subgraph "cluster_{side}" {{ label="{side}";')
        for n in graph:
            if where(n) == side:
                lines.append(f'    {_id(n)} [label="{n}"];')
        lines.append("  }")
    for a, b, t, kind in edges(graph):
        style = "dashed" if kind == "action" else "solid"
        lines.append(f'  {_id(a)} -> {_id(b)} [label="{t}", style={style}, fontsize=9];')
    lines.append("}")
    return "\n".join(lines)


def to_mermaid(graph):
    lines = ["flowchart LR"]
    for side in ("robot", "laptop / other"):
        lines.append(f'  subgraph {_id(side)}["{side}"]')
        for n in graph:
            if where(n) == side:
                lines.append(f'    {_id(n)}["{n}"]')
        lines.append("  end")
    for a, b, t, kind in edges(graph):
        arrow = "-.->" if kind == "action" else "-->"
        lines.append(f'  {_id(a)} {arrow}|"{t}"| {_id(b)}')
    return "\n".join(lines)


def to_md(graph):
    lines = [f"# ROS graph ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    for n in sorted(graph):
        g = graph[n]
        lines.append(f"## {n}  ({where(n)})")
        for key, title in (("pub", "publishes"), ("sub", "subscribes"), ("srv", "services"),
                           ("act_srv", "action servers"), ("act_cli", "action clients")):
            if g[key]:
                lines.append(f"- {title}: " + ", ".join(f"`{t}`" for t, _ in g[key]))
        lines.append("")
    return "\n".join(lines)


def to_html(graph):
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ROS node graph</title>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<style>body{{font-family:sans-serif;margin:20px}} pre.lists{{background:#f4f4f4;padding:10px}}</style></head><body>
<h2>ROS node graph ({time.strftime('%Y-%m-%d %H:%M')})</h2>
<p>Solid arrows = topics (publisher &rarr; subscriber). Dashed = actions (client &rarr; server).</p>
<div class="mermaid">
{to_mermaid(graph)}
</div>
<h3>Every node</h3><pre class="lists">{to_md(graph).replace('<', '&lt;')}</pre>
<script>mermaid.initialize({{startOnLoad:true, flowchart:{{useMaxWidth:false}}}});</script>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description="Save the running ROS graph as .html / .dot / .md")
    ap.add_argument("--all", action="store_true", help="include ROS internals")
    ap.add_argument("--wait", type=float, default=3.0, help="seconds to let discovery finish")
    ap.add_argument("--out", default=os.path.expanduser("~/pill_tests"))
    args, _ = ap.parse_known_args()
    import rclpy
    rclpy.init()
    node = rclpy.create_node("_node_graph")
    t0 = time.time()
    while time.time() - t0 < args.wait:
        rclpy.spin_once(node, timeout_sec=0.2)
    graph = collect(node, args.all)
    node.destroy_node()
    rclpy.try_shutdown()
    if not graph:
        print("No nodes found. Are the nodes running, and is ROS_DOMAIN_ID the same here?")
        return
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"node_graph_{time.strftime('%Y%m%d_%H%M%S')}")
    for ext, text in (("dot", to_dot(graph)), ("md", to_md(graph)), ("html", to_html(graph))):
        with open(f"{base}.{ext}", "w") as f:
            f.write(text)
    print(f"{len(graph)} nodes, {len(edges(graph))} connections")
    print(f"Saved {base}.html (open in a browser), {base}.dot, {base}.md")
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", f"{base}.dot", "-o", f"{base}.png"], check=False)
        print(f"      {base}.png")
