#!/bin/bash
# Print which network leaf switch each node of the current Slurm job is connected to.
#
# Why this matters: GPU nodes hang off "leaf" switches (9-11 nodes each). Traffic between
# nodes on the same leaf stays local; traffic between different leaves goes through a shared
# "spine" switch. In our tests crossing the spine cost <1% for large messages and 6-12% at
# 1 MB (job 29443422), so placement is not a problem, but every benchmark still records it
# in case a result looks odd later.
#
# Usage (inside a job):  scripts/show_placement.sh
# Output, one line per node:  node l50075 leaf=isw50002

# Go through the nodes of this job one by one (expands e.g. l[50060,50063] to two names).
for node in $(scontrol show hostnames "$SLURM_JOB_NODELIST"); do
  # `scontrol show topology node=<name>` lists only the switches above this node, one per level:
  #   SwitchName=isw50002 Level=0 LinkSpeed=1 Nodes=l[50054,...]      <- leaf switch
  #   SwitchName=isw50105 Level=1 ...                                  <- spine switch
  # Asking per node is fast (one call each). The first version read the full switch list and
  # expanded every switch's node list for every job node (~1200 scontrol calls at 16 nodes),
  # which kept all GPUs of job 29443273 idle for ~5 minutes.
  leaf_line=$(scontrol show topology node="$node" | grep 'Level=0')
  leaf=$(echo "$leaf_line" | grep -o 'SwitchName=[^ ]*')   # keep only "SwitchName=isw50002"
  leaf=${leaf#SwitchName=}                                   # drop the "SwitchName=" prefix
  echo "node $node leaf=${leaf:-?}"                          # "?" if the node was not found
done
