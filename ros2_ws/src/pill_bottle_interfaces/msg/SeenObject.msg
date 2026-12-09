# One bottle or bin the head camera located (look_server).
string kind                      # bottle | bin
geometry_msgs/Point position     # odom (m)
geometry_msgs/Point position_base  # base_link at the time it was seen (m)
float32 confidence
string orientation               # bottles: upright | tilted | lying
float32 tilt_deg
float32 surface_z
float32 axis_yaw
uint32 num_points
float32 rim_z                    # bin: rim height (m)
bool in_bin                      # bottles: seen inside the bin (box inside the bin's box, behind its front wall)
