import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

radius = 6371
gravity = .00981

print('Choose a trajectory:')
print('1. Circular')
print('2. Elliptical')
print('3. Parabolic')
print('4. Hyperbolic')
print('5. Collision with Earth')

c = int(input('Enter your choice: '))

x = 7000
y = 0

r = np.sqrt(x**2 + y**2)
mu = gravity * radius**2

circularspeed = np.sqrt(gravity*radius**2/r)
escapespeed = np.sqrt(2 * mu / r)
minspeed = np.sqrt((2 * mu * radius) / (r * (r + radius)))

if c == 1:
    print(f'\nSuggested vx = 0 and vy = {circularspeed:.2f} for Circular orbit.')
elif c == 2:
    print(f'\nSuggested vx = 0 and vy between {minspeed:.2f} and {escapespeed:.2f} (not {circularspeed:.2f}) for Elliptical orbit.')
elif c == 3:
    print(f'\nSuggested vx = 0 and vy = {escapespeed:.2f} for Parabolic trajectory.')
elif c == 4:
    print(f'\nSuggested vx = 0 and vy > {escapespeed:.2f} for Hyperbolic trajectory.')
elif c == 5:
    print(f'\nSuggested vx = 0 and vy <= {minspeed:.2f} for Collision.')

vx = float(input('vx = '))
vy = float(input('vy = '))

dt = 1

x_data = [x]
y_data = [y]

angles = []

distance = 0
speeds = [np.sqrt(vx**2 + vy**2)]

for i in range(10000):
    r = np.sqrt(x**2 + y**2)

    if r < radius:
        break

    g = gravity*(radius/r)**2

    ax = -g*x/r
    ay = -g*y/r

    vx = vx + ax*dt
    vy = vy + ay*dt

    x = x + vx*dt
    y = y + vy*dt

    x_data.append(x)
    y_data.append(y)

    speed = np.sqrt(vx**2 + vy**2)
    speeds.append(speed)

    # for tangent lines
    angles.append(np.arctan2(vy, vx))


distance_trapezoid = np.trapezoid(speeds, dx=dt)
print(f'\nThe length of the arc is {distance_trapezoid:.2f} km')

x_arr = np.array(x_data)
y_arr = np.array(y_data)
r_arr = np.sqrt(x_arr**2 + y_arr**2)

work_exact = mu * (1 / r_arr[-1] - 1 / r_arr[0])

dx = np.diff(x_arr)
dy = np.diff(y_arr)

gx = -mu * x_arr[:-1] / r_arr[:-1]**3
gy = -mu * y_arr[:-1] / r_arr[:-1]**3

work_numerical = np.sum(gx * dx + gy * dy)


delta_ke = 0.5 * (speeds[-1]**2 - speeds[0]**2)

print(f"\nAnalytical Work (per kg): {work_exact:.4f} km²/s² ({work_exact * 1e6:.2f} J/kg)")
print(f"\nNumerical Work (per kg): {work_numerical:.4f} km²/s²")
print(f"\nChange in KE (per kg): {delta_ke:.4f} km²/s²")

fig, ax = plt.subplots(figsize=(7, 7))

# Draw Earth (static)
theta = np.linspace(0, 2*np.pi, 100)
ax.fill(radius*np.cos(theta), radius*np.sin(theta), color='b', label='Earth')

# Set fixed axis bounds so the camera doesn't jump around during animation
max_extent = max(np.max(np.abs(x_data)), np.max(np.abs(y_data))) * 1.1
ax.set_xlim(-max_extent, max_extent)
ax.set_ylim(-max_extent, max_extent)
ax.set_aspect('equal')
ax.set_xlabel('x (km)')
ax.set_ylabel('y (km)')
ax.set_title('Trajectory Animation')
ax.grid(True)

# Create empty plot artists to update each frame
trail, = ax.plot([], [], color='b', lw=1.5)
satellite, = ax.plot([], [], 'ro', markersize=6)
tangent_line, = ax.plot([], [], color='black', lw=1)

l = distance_trapezoid / 20  # half-length of tangent vector (km)
t = np.linspace(-l, l, 2)    # 2 points are enough for a straight line

# Step size so the animation runs in a few seconds instead of 10,000 frames
step = max(1, len(x_data) // 250)
frames = range(1, len(x_data), step)

def update(frame):
    # 1. Update trajectory trail and current position
    trail.set_data(x_data[:frame], y_data[:frame])
    satellite.set_data([x_data[frame]], [y_data[frame]])

    # 2. Update tangent line (angles[i] corresponds to x_data[i+1])
    angle = angles[frame - 1]
    xtangent = np.cos(angle) * t + x_data[frame]
    ytangent = np.sin(angle) * t + y_data[frame]
    tangent_line.set_data(xtangent, ytangent)

    return trail, satellite, tangent_line

# Keep a reference to `ani` so Python's garbage collector doesn't kill it
ani = FuncAnimation(fig, update, frames=frames, interval=20, blit=False)

plt.show()