import matplotlib.pyplot as plt
visual_style = {}
visual_style["layout"] = igraph.Layout(graph.vs['location'])
visual_style["vertex_size"] = 20
visual_style["vertex_label"] = graph.vs["name"]
visual_style["bbox"] = (300, 300)
visual_style["margin"] = 20
fig, ax = plt.subplots(figsize=(16, 9))
igraph.plot(graph, target=ax, **visual_style)
plt.show()