"""Math-first ADAS stack (new, independent of legacy src/).

Conventions (CARLA left-handed, see docs/project_design/ALGORITHM_AND_MATHEMATICAL_FOUNDATIONS.md §0):
x forward/east, y right/south, yaw psi measured from +x toward +y (clockwise seen from above).
e_y > 0: vehicle right of path. kappa > 0: right turn. delta > 0: steer right. SI units, radians.
"""
