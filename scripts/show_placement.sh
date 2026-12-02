#!/bin/bash
# Print which network leaf switch each node of the current Slurm job is connected to.
#
# Why this matters: GPU nodes hang off "leaf" switches (9-11 nodes each). Traffic between
# nodes on the same leaf stays local; traffic between different leaves goes through a shared
# "spine" switch and was ~2.3x slower in our tests. So every benchmark records its placement.
#
# Usage (inside a job):  scripts/show_placement.sh
# Output, one line per node:  node l50075 leaf=isw50002

# `scontrol show topology` lists every switch. Level=0 lines are the leaf switches, e.g.
#   SwitchName=isw50002 Level=0 LinkSpeed=1 Nodes=l[50054,50057,50060,...]
leaf_lines=$(scontrol show topology | grep 'Level=0')

# Go through the nodes of this job one by one (expands e.g. l[50060,50063] to two names).
for node in $(scontrol show hostnames "$SLURM_JOB_NODELIST"); do
  leaf="?"
  # Check each leaf switch: is our node in its node list?
  while read -r switch_field level_field speed_field nodes_field; do
    switch_nodes=${nodes_field#Nodes=}                 # drop the "Nodes=" prefix
    if scontrol show hostnames "$switch_nodes" | grep -qx "$node"; then
      leaf=${switch_field#SwitchName=}                 # drop the "SwitchName=" prefix
    fi
  done <<< "$leaf_lines"
  echo "node $node leaf=$leaf"
done
