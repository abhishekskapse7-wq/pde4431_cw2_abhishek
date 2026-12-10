# Shelf Loader: a 4-joint R-R-R-P arm with a telescopic forearm (PDE4431 Coursework 2)

**Module:** PDE4431 Robot Manipulation · **Language:** Python · **Author:** Abhishek

🎥 **Demo video:** 
🌐 **Live simulator (click to open, it starts by itself):** https://raw.githack.com/abhishekskapse7-wq/pde4431_cw2_abhishek/main/index.html

This project designs and tests a robot arm in simulation. The arm picks three cubes up from the floor and places them in a three-level bookcase. Each cube has its own slot, and each slot is on a different level and at a different position. All of the robotics maths is written in Python (`robot.py`). The web page runs that same Python file in the browser using Pyodide, and uses three.js only to draw the 3D scene.

---

## 1. Robot design

The robot is a **floor-mounted industrial-style arm**, with its base bolted to the floor. It has 4 joints, and the last one is prismatic.

| Joint | Type | Hardware |
|---|---|---|
| J1 Base yaw | Revolute | A turret turning on a fixed pedestal |
| J2 Shoulder pitch | Revolute | A clevis on top of the turret, 0.65 m above the floor |
| J3 Elbow pitch | Revolute | Joins the upper arm and the forearm |
| J4 Telescopic forearm | **Prismatic** | A three-stage telescope: an outer sleeve fixed to the elbow and three nested tubes. The innermost tube carries the gripper. |

**How the telescopic link works.** Each tube slides out by one third of the extension, the way a telescopic boom does. When retracted, the forearm is 0.32 m from the elbow to the gripper. Fully extended, it reaches 0.695 m, a stroke of 0.375 m. The tubes always overlap by at least 40 mm, and nothing sticks out behind the elbow. Because the prismatic joint slides the gripper **along the forearm**, the pick from the floor is a telescope-only move: the forearm points straight down, extends onto the cube and retracts to lift it.

### D-H parameters (standard convention: Tᵢ = Rz(θᵢ)·Tz(dᵢ)·Tx(aᵢ)·Rx(αᵢ))

| Axis (i) | aᵢ (m) | αᵢ | dᵢ (m) | θᵢ | Joint variable range |
|---|---|---|---|---|---|
| 1 (R) base yaw | 0 | 90° | 0.65 | **θ₁** | −170° … 170° |
| 2 (R) shoulder pitch | 0.40 | 0° | 0 | **θ₂** | −45° … 110° |
| 3 (R) elbow pitch | 0 | 90° | 0 | **θ₃** + 90° | −150° … 150° |
| 4 (P) telescopic forearm | 0 | 0° | 0.32 + **d₄** | 0° | d₄ = 0 … 0.375 m |

⁰T₄ = ⁰T₁ · ¹T₂ · ²T₃ · ³T₄

* **Coordinate frame:** the origin is at the centre of the base on the floor. Z points up, and +X points at the bookcase.
* **α₁ = 90°** turns the shoulder and elbow axes horizontal, so the arm works in a vertical plane that the base turns.
* **The +90° offset on θ₃ together with α₃ = 90°** points z₃ along the forearm. Joint 4 then slides the gripper straight along the forearm, which is exactly what a telescope does.
* **Approach angle:** the forearm angle from horizontal is θ₂ + θ₃. It is −90° (straight down) for floor picks. Inside the bookcase the planner chooses it automatically: about −28° for level 1, −34° for level 2 and −16° for level 3.

## 2. The scene

| Item | Position |
|---|---|
| Bookcase | One unit 0.92 m wide and 0.30 m deep. Its front face is 0.76 m in front of the robot. It has three levels, with top surfaces at **0.20 m, 0.45 m and 0.70 m**, and its top is at 1.00 m. |
| Slot 1 | Level 1 (low), left side: (0.86, 0.24, 0.20) |
| Slot 2 | Level 2 (middle), centre: (0.86, 0.00, 0.45) |
| Slot 3 | Level 3 (top), right side: (0.86, −0.24, 0.70) |
| Cubes 1-3 | 6 cm cubes on the floor, 0.39 m from the base at 125°, 165° and −150° (behind the robot) |

## 3. Using the simulator

The left panel works like a teach pendant:

* **Pick 1 & Place / Pick 2 & Place / Pick 3 & Place:** runs the full animated sequence for that cube. **Run all three** does the whole task. You can pause the animation and change the playback speed.
* **Drag the gripper:** grab the arrows on the blue handle at the gripper and move it. Inverse kinematics is solved live in Python. The handle turns red, and the panel says why, if the point is out of reach or would cause a collision.
* **Extend telescopic link (d₄):** a large slider for the prismatic joint. There are also sliders for θ₁, θ₂ and θ₃ (forward kinematics). A slider move that would hit something is blocked.
* **Close / Open gripper:** pick up any cube by hand. A released cube drops onto the surface below it.
* **Home:** an animated, collision-checked return to the home pose.
* **Live D-H table and ⁰T₄ matrix:** update as the robot moves, with the joint variables highlighted.
* **Clearance monitor:** shows the tightest clearance and which part it belongs to.
* **View options:** joint frames, the reachable workspace cloud, the gripper path and camera presets.

### What happens in one pick-and-place
1. Turn the base towards the cube (only the base joint moves).
2. Move above the cube with the forearm pointing straight down.
3. Extend the telescope down onto the cube, close the gripper, and retract the telescope to lift it. **Only the prismatic joint moves.**
4. Set the arm to the angle it needs for the target level while it is still in the free space behind the robot. Then turn **only the base** to face the slot.
5. Slide into the level in a straight horizontal line at a constant gripper angle, lower the cube onto the board, open the gripper, rise 5 cm and withdraw in a straight line.
6. Return home by turning the base away from the bookcase first, then folding the arm.

Every move uses a **quintic (5th-order) profile**, so position, velocity and acceleration are all zero at the start and end of each move. The duration of each move comes from the joint speed limits.

### Safety rules (checked on every frame)
* **The arm keeps at least 20 mm from the bookcase, the floor and the other cubes.** The arm here means the upper arm, sleeve and every telescope tube, each modelled at its drawn size.
* **The arm also keeps at least 20 mm from its own pedestal, turret and shoulder housing.** The forearm, the gripper and the upper arm are all checked, as is the gripper folding back onto the upper arm.
* **The gripper and the carried cube keep at least 5 mm from everything.** The gripper is modelled as its palm and two finger plates.
* **The only contacts allowed** are the gripper on the cube it is picking or releasing, and a cube resting on the floor or a shelf.
* **The planner refuses any motion that breaks these rules.** When you drag or move a slider, an unsafe pose is blocked.

### Techniques beyond the taught material
1. **Closed-form IK for a revolute-revolute-prismatic chain with a chosen approach angle.** The elbow must lie on the line back from the target and on the circle around the shoulder, which gives a quadratic in the telescope length.
2. **Automatic choice of the approach angle.** For each slot, every angle and both IK branches are checked for collisions along the whole insertion path. The angle with the most clearance is used.
3. **Redundancy handling during interactive drag.** The arm has 4 joints for 3 coordinates. The solver keeps the telescope length if it can, and otherwise picks the nearest length that gives a collision-free pose.
4. **A full collision and self-collision model:** capsules, the gripper's finger plates, exact vertical-cylinder distances and segment distances.
5. **Design by search.** The link lengths, shoulder height and bookcase layout were chosen by searching many designs with the collision checker. 0.65 m is the lowest shoulder height that reaches every slot safely.
6. **Python running in the browser (Pyodide)**, with interactive 3D drawn by three.js.
7. **Automated tests (`pytest`)** for FK, the telescope geometry, IK, drag safety and a collision-free task in every pick order.

### Results
* All four required positions (floor and three shelf levels) are reached exactly.
* The full three-cube task takes **about 92 s** at 1× (the page can play it faster). **Nothing touches**: the arm keeps at least **20 mm** from everything, and every joint stays within its limits.

## 4. How to run

**Online:** open the live simulator link above. The first load takes about 10–15 seconds while the page downloads Python (Pyodide) and three.js.

**On your own computer:** double-click `index.html`. An internet connection is needed the first time, because the page downloads Python (Pyodide) and three.js. You can also serve the folder with `python -m http.server 8000` and open http://localhost:8000.

The page keeps an embedded copy of `robot.py` for when it is opened by double-click. After changing `robot.py`, run `python sync_page.py` to refresh that copy.

**Tests and a quick check without a browser:**

```bash
pip install -r requirements.txt
pytest -q
python robot.py
```

## 5. Files

```
index.html          The interactive simulator (three.js drawing + Pyodide)
robot.py            All the robotics: D-H, FK, IK, trajectory planning, collisions
sync_page.py        Copies robot.py into index.html (for double-click use)
tests/test_robot.py Automated checks
requirements.txt    pytest (the page itself needs nothing installed)
```
