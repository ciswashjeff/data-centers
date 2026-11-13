import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import functions as func

PG = func.loadPowerGrid('sample-data/sample_edgelist.csv', 'sample-data/sample_nodelist.csv')
attributeTable = pd.read_csv("sample-data/attributeTable.csv", sep='\t').set_index('nodeType')
powerInfo = func.calculateNodePower(PG, attributeTable)
print(powerInfo)

attribute = list(powerInfo['supply'])

nodes = [n for n in PG.nodes]

attribute = dict(zip(nodes, attribute))
nx.set_node_attributes(PG, attribute, "power")

for [n for n, power in PG.nodes(data="power") if power > 0]:
    