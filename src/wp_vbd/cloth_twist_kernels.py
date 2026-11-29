"""Native-only command/record kernels for the matched twist reference."""
import warp as wp


@wp.kernel
def impose(ids:wp.array(dtype=wp.int32),x:wp.array2d(dtype=wp.vec3),v:wp.array2d(dtype=wp.vec3),clock:wp.array(dtype=wp.int32),
           x0:wp.array(dtype=wp.vec3),x1:wp.array(dtype=wp.vec3),v0:wp.array(dtype=wp.vec3),v1:wp.array(dtype=wp.vec3)):
    i=wp.tid();k=ids[i];t=clock[0]
    x0[k]=x[t,i];x1[k]=x[t,i];v0[k]=v[t,i];v1[k]=v[t,i]


@wp.kernel
def restore_pin_velocity(ids:wp.array(dtype=wp.int32),v:wp.array2d(dtype=wp.vec3),clock:wp.array(dtype=wp.int32),out:wp.array(dtype=wp.vec3)):
    i=wp.tid();out[ids[i]]=v[clock[0],i]


@wp.kernel
def record(x:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),clock:wp.array(dtype=wp.int32),
           positions:wp.array2d(dtype=wp.vec3),velocities:wp.array2d(dtype=wp.vec3)):
    i=wp.tid();positions[clock[0],i]=x[i];velocities[clock[0],i]=v[i]


@wp.kernel
def bump(clock:wp.array(dtype=wp.int32)):
    clock[0]+=1
