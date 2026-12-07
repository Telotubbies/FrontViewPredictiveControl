# Lane Detection Visualization — Best Practices จาก Research

เอกสารนี้สรุป best practices สำหรับการวาดผลการจับ lane บน HMI/dashboard
โดยอ้างอิงจากงานวิจัยและการปฏิบัติจริงของ Tesla FSD, Waymo, และ academic papers

---

## 1. หลักการสำคัญ (จาก Tesla FSD + Research)

### 1.1 Vector-based Rendering (Tesla FSD v10.11+)
> Tesla เปลี่ยนจาก raster-based (วาดจุดทูล) เป็น **vector-based graphics**
> ทำให้ lane คมชัด ไม่ pixelate และ scale ได้ทุกขนาด

| Approach | ข้อดี | ข้อเสีย | ใช้เมื่อ |
|---|---|---|---|
| **Raster** (fillPoly + addWeighted) | เร็ว, เข้ากับ OpenCV | pixelate, ไม่ scale | debug/development |
| **Vector** (polylines + curves) | คมชัด, scale ได้, animate ได้ | ช้ากว่าเล็กน้อย | production HMI |

**แนะนำ**: ใช้ vector-based (`cv2.polylines` + `cv2.LINE_AA`) สำหรับ production
และ raster (`fillPoly` + `addWeighted`) สำหรับ debug mode

### 1.2 Information Layers (Tesla FSD approach)
```
Layer 1: Camera RGB (พื้นหลัง)
Layer 2: Lane area fill (semi-transparent green) ← แสดงว่า "อยู่ในเลน"
Layer 3: Lane boundary lines (solid/dashed, colored)
Layer 4: Centerline / reference path (dotted)
Layer 5: MPC planned trajectory (bright, animated)
Layer 6: Confidence border (frame edge color)
Layer 7: HUD text (speed, CTE, confidence)
```

### 1.3 Trust Through Transparency (Waymo approach)
> Waymo แสดงสิ่งที่รถ "เห็น" เป็น glowing outlines เพื่อสร้างความเชื่อมั่น
> ผู้ขับเห็นว่ารถเข้าใจสภาพแวดล้อมจริง

- แสดงเฉพาะข้อมูลที่ **confidence สูง** เป็นสีสด
- ข้อมูล **confidence ต่ำ** ให้จางลง (faded) หรือไม่แสดง
- ถ้า **lane lost** ให้แสดง warning ชัดเจน ไม่ใช่แค่หายไป

---

## 2. การเลือกสี (Color Scheme)

### 2.1 Semantic Color Mapping (แนะนำ)
```python
# ✅ Best Practice — สีตามความหมาย
LANE_LEFT_COLOR   = (255, 220, 0)    # เหลือง — เส้นซ้าย (ตามมาตรฐานจราจร)
LANE_RIGHT_COLOR  = (60, 130, 255)   # น้ำเงิน — เส้นขวา
LANE_CENTER_COLOR = (0, 220, 100)    # เขียว — centerline (ทางเดิน)
LANE_AREA_FILL    = (0, 180, 0, 60)  # เขียวโปร่งใส — พื้นที่เลน
LANE_LOST_COLOR   = (255, 80, 80)    # แดง — สูญเสียเลน
MPC_TRAJ_COLOR    = (0, 255, 255)    # ฟ้าสว่าง — เส้นทาง MPC
REF_PATH_COLOR    = (255, 165, 0)    # ส้ม — reference path
```

### 2.2 ทำไมใช้สีเหลือง/น้ำเงินสำหรับ left/right?
- **เหลือง** = สีเส้นจราจรจริง (lane marking สีเหลือง)
- **น้ำเงิน** = contrast สูงกับเหลือง แยกได้ชัด (color blindness friendly)
- Tesla ใช้สีขาวสำหรับ lane ปกติ และ **น้ำเงิน** เมื่อกำลังเปลี่ยนเลน

### 2.3 Confidence-based Color Fading
```python
# ✅ Best Practice — สีจางลงตาม confidence
def lane_color_by_confidence(base_color, confidence):
    """Fade color toward background as confidence drops."""
    alpha = max(0.2, min(1.0, confidence))
    return tuple(int(c * alpha + bg * (1 - alpha)) 
                 for c, bg in zip(base_color, BG_COLOR))

# confidence > 0.8 → สีเต็ม
# confidence 0.4-0.8 → สีจางลง 50%
# confidence < 0.4 → สีแดง warning + จางมาก
```

---

## 3. การวาด Lane Area (Polygon Fill)

### 3.1 Best Practice จาก OpenCV Community
```python
# ✅ Best Practice — วาด area fill ก่อน lines (lines ทับบน fill)
overlay = rgb.copy()

# 1. Fill lane area (semi-transparent)
if left_pts is not None and right_pts is not None:
    poly = np.vstack([left_pts, right_pts[::-1]])  # ปิด polygon
    fill = overlay.copy()
    cv2.fillPoly(fill, [poly], LANE_AREA_COLOR)
    overlay = cv2.addWeighted(overlay, 0.75, fill, 0.25, 0)  # 25% opacity

# 2. Draw boundary lines ON TOP (anti-aliased)
cv2.polylines(overlay, [left_pts], False, LANE_LEFT_COLOR, 3, cv2.LINE_AA)
cv2.polylines(overlay, [right_pts], False, LANE_RIGHT_COLOR, 3, cv2.LINE_AA)

# 3. Draw centerline
cv2.polylines(overlay, [center_pts], False, LANE_CENTER_COLOR, 2, cv2.LINE_AA)
```

### 3.2 Alpha Blending Math (จาก LearnOpenCV)
```
output = alpha * foreground + (1 - alpha) * background
```
- `alpha = 0.25` สำหรับ lane area (โปร่งใส เห็นถนนอยู่)
- `alpha = 0.40` สำหรับ debug mode (เห็นชัด)
- `alpha = 1.00` สำหรับ boundary lines (ทึบ คมชัด)

### 3.3 ห้ามทำ
```python
# ❌ ไม่ดี — fill ทับเส้น ทำให้เส้นไม่ชัด
cv2.fillPoly(overlay, [poly], LANE_AREA_COLOR)  # ทึบเกินไป

# ❌ ไม่ดี — ไม่มี anti-aliasing เส้นขรุขระ
cv2.polylines(overlay, [pts], False, color, 3)  # ไม่มี cv2.LINE_AA

# ❌ ไม่ดี — alpha สูงเกินไป บังภาพกล้อง
overlay = cv2.addWeighted(overlay, 0.3, fill, 0.7, 0)  # 70% fill = บังหมด
```

---

## 4. การวาด Lane Lines (Boundary)

### 4.1 Solid vs Dashed (จาก BSCNNLaneNet + Visteon)
```python
# ✅ Best Practice — จำแนกประเภทเส้นจาก marking_type
def draw_lane_line(overlay, pts, marking_type="solid"):
    if marking_type == "solid":
        # เส้นทึบต่อเนื่อง
        cv2.polylines(overlay, [pts], False, color, 3, cv2.LINE_AA)
    elif marking_type == "dashed":
        # เส้นประ — วาดเป็น segment สั้นๆ
        for i in range(0, len(pts) - 1, 4):  # ทุก 4 points = 1 dash
            end = min(i + 2, len(pts) - 1)
            cv2.polylines(overlay, [pts[i:end+1]], False, color, 3, cv2.LINE_AA)
    elif marking_type == "unknown":
        # เส้นประบางๆ แสดงความไม่แน่ใจ
        cv2.polylines(overlay, [pts], False, color, 1, cv2.LINE_AA)
```

### 4.2 Line Thickness ตามระยะ (Perspective)
```python
# ✅ Best Practice — เส้นหนาขึ้นเมื่อใกล้ (perspective effect)
def draw_lane_with_perspective(overlay, pts):
    for i in range(len(pts) - 1):
        # คำนวณ thickness ตาม y-coordinate (ใกล้ = หนา)
        y_avg = (pts[i][1] + pts[i+1][1]) / 2
        thickness = max(1, int(3 * (y_avg / overlay.shape[0])))
        cv2.line(overlay, pts[i], pts[i+1], color, thickness, cv2.LINE_AA)
```

### 4.3 Glow Effect (Tesla-style)
```python
# ✅ Best Practice — เส้น lane มี glow รอบๆ สำหรับ production HMI
def draw_glow_line(surface, color, start, end, width=3):
    # วาด glow รอบๆ (สีจาง หนากว่า)
    for w, alpha in [(width + 6, 0.15), (width + 3, 0.3), (width, 1.0)]:
        glow_color = fade_color(color, alpha)
        aa_line(surface, glow_color, start, end, w)
```

---

## 5. การวาด MPC Trajectory

### 5.1 Color Coding ตาม Action (Tesla approach)
```python
# ✅ Best Practice — สี trajectory บอก action ของรถ
def trajectory_color(accel, brake):
    if brake > 0.1:
        return (255, 80, 80)     # แดง = เบรก
    elif accel > 0.5:
        return (0, 220, 100)     # เขียว = เร่ง
    else:
        return (0, 255, 255)     # ฟ้า = cruise
```

### 5.2 Animated Dots (Tesla FSD)
```python
# ✅ Best Practice — จุดเคลื่อนไปตาม trajectory แสดงทิศทาง
def draw_trajectory_dots(surface, pts, time_offset):
    n_dots = min(5, len(pts))
    spacing = max(1, len(pts) // n_dots)
    for i in range(n_dots):
        idx = int((time_offset * 10 + i * spacing) % len(pts))
        pt = pts[idx]
        # จุดเคลื่อนที่ (animated)
        draw_glow_circle(surface, MPC_TRAJ_COLOR, pt, radius=4)
```

### 5.3 Path Projection บน Camera (IPM)
```python
# ✅ Best Practice — ใช้ Inverse Perspective Mapping (IPM)
def project_vehicle_frame_to_image(x_fwd, y_lat, cam_h, cam_w, fov_deg=90):
    """Project (forward, lateral) in vehicle frame to image pixel."""
    f = cam_w / (2 * math.tan(math.radians(fov_deg) / 2))
    cx, cy = cam_w // 2, cam_h // 2
    if x_fwd < 1.0:
        return None
    px = int(cx - f * y_lat / x_fwd)
    py = int(cy + f * 0.5 / x_fwd)  # camera height offset
    return (px, py)
```

---

## 6. การวาด BEV (Bird's Eye View)

### 6.1 BEV Layout (จาก Semi-Local 3D Lane Detection paper)
```
┌─────────────────────────────┐
│      ↑ forward (x+)         │
│      │                      │
│  ────┼──── lane center      │
│  │   │   │                  │
│  L   R   ← lateral (y+)     │
│  │   │   │                  │
│  ────┴────                   │
│      │                      │
│     [CAR]                   │
└─────────────────────────────┘
```

### 6.2 BEV Best Practices
```python
# ✅ Best Practice — BEV rendering
PX_PER_M = 4.0  # 4 pixels per meter (adjustable)
BEV_RANGE_M = 60  # แสดง 60m ข้างหน้า

def draw_bev(surface, frame_state):
    cx = surface.get_width() // 2
    cy = surface.get_height() - 50  # รถอยู่ล่างกลาง

    # 1. วาด grid ทุก 10m
    for d in range(10, BEV_RANGE_M, 10):
        y = cy - int(d * PX_PER_M)
        draw_grid_line(surface, y, f"{d}m")

    # 2. วาดรถ (รูปสี่เหลี่ยม)
    draw_vehicle_rect(surface, cx, cy)

    # 3. วาด lane boundaries (จาก reference_path)
    draw_bev_lanes(surface, frame_state.reference_path, cx, cy)

    # 4. วาด MPC trajectory
    draw_bev_trajectory(surface, frame_state.mpc_trajectory, cx, cy)

    # 5. วาด heading arrow
    draw_heading_arrow(surface, cx, cy, frame_state.vehicle_yaw)
```

### 6.3 BEV vs 3D Perspective
| Aspect | BEV (top-down) | 3D Perspective (Tesla) |
|---|---|---|
| ความเข้าใจ | ง่าย เหมือนแผนที่ | เหมือนมองผ่านกระจก |
| ระยะ | แม่นยำ อ่านได้ | ใกล้แม่น ไกลบิดเบี้ยว |
| ความสมจริง | น้อย | มาก |
| Performance | เร็ว | ช้ากว่า (projection) |
| **แนะนำ** | debug + planning view | production HMI |

---

## 7. การแสดง Confidence / Uncertainty

### 7.1 Visual Encoding (จาก Uncertainty Estimation paper)
```python
# ✅ Best Practice — 3 ระดับการแสดง confidence
def render_lane_confidence(overlay, pts, confidence):
    if confidence > 0.7:
        # High confidence: เส้นเต็ม + area fill
        cv2.polylines(overlay, [pts], False, LANE_COLOR, 3, cv2.LINE_AA)
        fill_lane_area(overlay, pts, alpha=0.25)
    elif confidence > 0.4:
        # Medium confidence: เส้นประ + ไม่มี fill
        draw_dashed_line(overlay, pts, LANE_WARNING_COLOR)
    else:
        # Low confidence: เส้นจาง + warning text
        faded = fade_color(LANE_LOST_COLOR, 0.5)
        draw_dashed_line(overlay, pts, faded, thickness=1)
        cv2.putText(overlay, "LANE LOW CONF", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, LANE_LOST_COLOR, 2)
```

### 7.2 Confidence Border (Frame Edge)
```python
# ✅ Best Practice — สีขอบภาพบอก confidence
def confidence_border(surface, confidence):
    if confidence > 0.7:
        color = (0, 220, 100)   # เขียว
    elif confidence > 0.4:
        color = (255, 200, 0)   # เหลือง
    else:
        color = (255, 80, 80)   # แดง
    pygame.draw.rect(surface, color, (0, 0, W, H), 2)
```

### 7.3 Uncertainty Visualization (จาก Calibrating Perception paper)
- **Epistemic uncertainty** (model ไม่รู้) → แสดงเป็น **ช่องว่าง** (ไม่วาด)
- **Aleatoric uncertainty** (noise ในข้อมูล) → แสดงเป็น **เส้นหนา/บาง**
- **Temporal uncertainty** (เปลี่ยนทุก frame) → แสดงเป็น **flicker** (ใช้ EMA ลด)

---

## 8. Temporal Smoothing ของ Lane Rendering

### 8.1 ปัญหา Flicker
```python
# ❌ ไม่ดี — วาดจาก detection ดิบทุก frame → กระพริบ
def render_raw(mask, rgb):
    overlay = rgb.copy()
    cv2.polylines(overlay, [raw_pts], False, color, 3)
    return overlay

# ✅ Best Practice — EMA smoothing บน polynomial coefficients
class LaneRenderer:
    def __init__(self):
        self.smooth_coeffs = None
        self.alpha = 0.3  # smoothing factor

    def update(self, new_coeffs):
        if self.smooth_coeffs is None:
            self.smooth_coeffs = new_coeffs
        else:
            self.smooth_coeffs = (
                self.alpha * new_coeffs + 
                (1 - self.alpha) * self.smooth_coeffs
            )
        return self.smooth_coeffs
```

### 8.2 ข้อควรระวัง
- **อย่า smooth มากเกินไป** (alpha < 0.1) — lane ตามไม่ทันเมื่อเลี้ยว
- **หยุด smoothing เมื่อ lane lost** — ใช้ค่าล่าสุด ไม่ extrapolate
- **reset smoothing เมื่อเปลี่ยน lane** — ไม่งั้นเส้นกระตุก

---

## 9. Performance Optimization

### 9.1 Render Budget (จาก measurement)
| Operation | Time | ความจำเป็น |
|---|---|---|
| `cv2.fillPoly` (lane area) | 0.5ms | จำเป็น |
| `cv2.polylines` (boundary) | 0.3ms | จำเป็น |
| `cv2.addWeighted` (blend) | 0.8ms | จำเป็น |
| `cv2.resize` (overlay) | 0.5ms | จำเป็น |
| Glow effect (pygame) | 2.0ms | optional |
| Animated dots | 0.5ms | optional |
| **Total** | **~4.6ms** | < 8ms budget ✅ |

### 9.2 Optimization Tips
```python
# ✅ Best Practice — ลดการคำนวณซ้ำ
class LaneRenderer:
    def __init__(self):
        self._cached_overlay = None
        self._last_frame_hash = None

    def render(self, rgb, lane_data):
        # ถ้า frame เดิม + lane เดิม → ใช้ cache
        frame_hash = hash(rgb.tobytes()[:1000])  # quick hash
        if frame_hash == self._last_frame_hash:
            return self._cached_overlay
        # ... render ...
        self._cached_overlay = result
        self._last_frame_hash = frame_hash
        return result
```

### 9.3 Lightweight Mode
```python
# ✅ Best Practice — โหมดประหยัด CPU
if self.lightweight_vis:
    # ข้าม fillPoly + addWeighted (ช้า)
    # วาดเฉพาะ polylines บนภาพ
    cv2.polylines(overlay, [pts], False, color, 2, cv2.LINE_AA)
else:
    # โหมดเต็ม — area fill + glow + animation
    fill_lane_area(overlay, pts)
    draw_glow_line(overlay, color, start, end)
    draw_animated_dots(overlay, pts)
```

---

## 10. Checklist สำหรับ Lane Rendering

### 10.1 Camera Overlay
- [ ] ใช้ `cv2.LINE_AA` สำหรับ anti-aliased lines
- [ ] วาด area fill ก่อน boundary lines
- [ ] ใช้ `addWeighted` กับ alpha 0.25 (ไม่บังภาพ)
- [ ] สี left/right ต่างกัน (เหลือง/น้ำเงิน)
- [ ] แสดง centerline สีเขียว
- [ ] แสดง MPC trajectory สีฟ้าสว่าง
- [ ] Confidence border รอบภาพ
- [ ] แสดง speed text มุมล่าง

### 10.2 BEV / 3D View
- [ ] วาด grid ทุก 10m พร้อม label
- [ ] วาดรถเป็นสี่เหลี่ยม + heading arrow
- [ ] วาด lane boundaries จาก reference_path
- [ ] วาด MPC trajectory เป็นเส้นโค้ง
- [ ] ใช้ scale ที่เหมาะสม (4 px/m สำหรับ 60m range)
- [ ] แสดง title "BEV Map" หรือ "3D View"

### 10.3 Confidence Handling
- [ ] สี lane เปลี่ยนตาม confidence (สด → จาง → แดง)
- [ ] แสดง "LANE LOST" เมื่อ confidence < 0.2
- [ ] หยุดวาด area fill เมื่อ confidence < 0.4
- [ ] Confidence border เปลี่ยนสี (เขียว/เหลือง/แดง)

### 10.4 Temporal Stability
- [ ] EMA smoothing บน polynomial coefficients (alpha 0.3)
- [ ] หยุด smoothing เมื่อ lane lost
- [ ] reset smoothing เมื่อเปลี่ยน lane
- [ ] ไม่กระพริบ (flicker) ในสภาวะปกติ

---

## 11. เปรียบเทียบกับระบบปัจจุบัน

### ที่ทำถูกแล้ว ✅
| Feature | สถานะ | ไฟล์ |
|---|---|---|
| Area fill + addWeighted | ✅ alpha 0.25 | `lane_trajectory.py:2266-2270` |
| Anti-aliased lines | ✅ `cv2.LINE_AA` | `lane_trajectory.py:2274-2278` |
| Left/right สีต่างกัน | ✅ เหลือง/น้ำเงิน | `lane_trajectory.py:2274-2276` |
| Centerline สีเขียว | ✅ | `lane_trajectory.py:2278` |
| Confidence border | ✅ 3 ระดับ | `dashboard.py:339-347` |
| BEV grid + label | ✅ ทุก 10m | `dashboard.py:484-495` |
| MPC trajectory บน BEV | ✅ | `dashboard.py:510-525` |
| 3D perspective view | ✅ Tesla-style | `tesla_3d_view.py` |
| EMA smoothing | ✅ alpha 0.3 | `lane_lstm.py` |
| Lightweight mode | ✅ | `lane_trajectory.py:2300` |

### ที่ควรปรับปรุง ⚠️
| Feature | ปัจจุบัน | แนะนำ |
|---|---|---|
| Solid/dashed แยกกัน | วาดเส้นทึบทั้งหมด | ตรวจ `marking_type` จาก LaneExtractor |
| Confidence fading | สีคงที่ | สีจางลงตาม confidence |
| Glow effect | ไม่มี | เพิ่ม glow สำหรับ production HMI |
| Animated trajectory dots | ไม่มี | เพิ่มจุดเคลื่อนที่ตาม trajectory |
| Trajectory color by action | ฟ้าตลอด | เขียว=เร่ง, แดง=เบรก, ฟ้า=cruise |
| Line thickness perspective | คงที่ 3px | หนาขึ้นเมื่อใกล้ (perspective) |
| MPC projection บน camera | horizon คงที่ | ใช้ camera height + pitch |
| "LANE LOST" text | ไม่มี | แสดงขนาดใหญ่เมื่อ conf < 0.2 |

---

## 12. อ้างอิง

### Research Papers
1. **Semi-Local 3D Lane Detection with Uncertainty Estimation** (arXiv:2003.05257) — BEV tile representation + uncertainty
2. **CLRerNet: Improving Confidence of Lane Detection with LaneIoU** (WACV 2024) — confidence calibration
3. **BSCNNLaneNet** (MDPI Electronics 2025) — multi-lane visualization with different colors
4. **Calibrating Perception Uncertainty for Autonomous Driving** (2026) — uncertainty visualization
5. **Longitudinal effects of visualizing uncertainty** (ScienceDirect 2025) — user trust over time

### Industry Practices
6. **Tesla FSD Visualizations** (notateslaapp.com) — vector-based lanes, blue fill on lane change
7. **Waymo UX** (Medium) — trust through transparency, glowing outlines
8. **Tesla Autopilot Animation** (Electrek) — auto-zoom, lane change animation
9. **OpenCV Alpha Blending** (LearnOpenCV) — `addWeighted` math
10. **PyImageSearch Transparent Overlays** — HUD overlay best practices

### Standards
11. **ISA 101** — Industrial HMI color and layout
12. **ISO 15005** — Automotive HMI glance time ≤ 2s

---

*เอกสารนี้ควรอัปเดตเมื่อมีการเปลี่ยนแปลง lane rendering algorithm หรือเพิ่ม visualization feature ใหม่*
