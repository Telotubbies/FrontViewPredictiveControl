# HMI Best Practices — Factory Dashboard สำหรับ Autonomous Vehicle

เอกสารนี้สรุป best practices สำหรับหน้า HMI (Human-Machine Interface) ของระบบ LKA
โดยอ้างอิงมาตรฐาน **ISA 101** (Industrial HMI) และ **ISO 15005** (Automotive HMI)
ปรับใช้กับ pygame-based dashboard ของโปรเจกต์นี้

---

## 1. หลักการออกแบบ (Design Principles)

### 1.1 ISA 101 "High Performance HMI"
| หลักการ | ความหมาย | ประยุกต์ใช้ |
|---|---|---|
| **Hierarchy** | แบ่งระดับข้อมูล 3 ชั้น: Overview → Unit → Detail | หน้า dashboard = Overview, gauge panel = Unit, event list = Detail |
| **Level of Detail** | ผู้ขับต้องเห็นข้อมูลที่จำเป็นในแวบแรก | ความเร็ว + เลน status + ADAS warning = 3 สิ่งหลัก |
| **Color by Exception** | ใช้สีเฉพาะเมื่อค่าผิดปกติ ปกติใช้สีเทา/น้ำเงิน | สีเขียว/เหลือง/แดง เฉพาะ warning/error/critical |
| **Minimal Animation** | ไม่ animate ค่าตัวเลข ยกเว้น alarm flashing | needle gauge ขยับได้ แต่ตัวเลขดิจิทัลต้องอ่านทันที |
| **Consistent Layout** | ตำแหน่งคงที่ทุก frame ผู้ขับจดจำได้ | ใช้ `HmiLayout` constants ไม่ย้าย gauge ระหว่าง frame |

### 1.2 Automotive HMI (ISO 15005)
- **Glance time ≤ 2 วินาที**: ผู้ขับมอง dashboard ไม่เกิน 2s ต่อครั้ง
- **Information priority**: Safety-critical > Operational > Diagnostic
- **No modal dialogs**: ห้ามมี popup บังข้อมูลหลัก
- **Day/Night mode**: ควรมีโหมดสว่าง/มืด (ปัจจุบันมีแค่ dark mode)

---

## 2. โครงสร้างไฟล์ HMI ที่แนะนำ

```
src/gui/hmi/
├── __init__.py              # Re-export: HmiTheme, HmiGaugeRenderer, EventTimelinePanel
├── theme.py                 # HmiColors, HmiFonts, HmiLayout, HmiTheme (singleton)
├── gauges/                  # ← แยก gauges เป็น module ย่อย
│   ├── __init__.py
│   ├── speedometer.py       # draw_speedometer()
│   ├── steering.py          # draw_steering()
│   ├── pedals.py            # draw_pedals()
│   ├── cte.py               # draw_cte()
│   ├── heading.py           # draw_heading_error()
│   ├── curvature.py         # draw_curvature()
│   ├── lane_confidence.py   # draw_lane_confidence()
│   ├── lane_health.py       # draw_lane_health()
│   └── mpc_status.py        # draw_mpc_status()
├── panels/                  # ← แยก panels ที่ไม่ใช่ gauge
│   ├── __init__.py
│   ├── event_timeline.py    # EventTimelinePanel
│   └── alarm_banner.py      # AlarmBanner (ถ้ามี)
├── widgets/                 # ← reusable widgets
│   ├── __init__.py
│   ├── arc.py               # _gauge_arc(), _aacircle(), _aaline()
│   ├── panel.py             # _rounded_panel()
│   └── text.py              # _text(), _font()
├── assets.py                # visual asset renderers (BEV, camera overlay)
└── renderer.py              # HmiGaugeRenderer (orchestrator — เรียก gauges/*)
```

### ทำไมต้องแยก?
- **speedo_gauges.py ปัจจุบันมี 1124 บรรทัด** — เกินขนาดที่ maintain สบาย
- แต่ละ gauge เป็น unit อิสระ แก้ที่เดียวไม่กระทบ gauge อื่น
- test เขียนง่าย — import เฉพาะ gauge ที่จะ test
- coverage วัดได้ต่อ gauge

---

## 3. Color Palette Best Practices

### 3.1 สีตามความหมาย (Semantic Colors)
```python
# ✅ ดี — ใช้สีตามความหมาย
color = HmiColors.STATUS_WARNING  # เหลือง = ระวัง

# ❌ ไม่ดี — ใช้ raw RGB
color = (255, 190, 0)  # สีอะไร? ทำไม?
```

### 3.2 Color Contrast (WCAG AA)
| พื้นหลัง | ตัวอักษร | Contrast Ratio | ใช้กับ |
|---|---|---|---|
| `BG_DARK (18,20,28)` | `TEXT_PRIMARY (235,238,245)` | 15.8:1 ✅ | ค่าหลัก |
| `BG_DARK` | `TEXT_SECONDARY (170,178,195)` | 9.2:1 ✅ | label |
| `BG_DARK` | `TEXT_DIM (110,120,140)` | 3.9:1 ⚠️ | unit/annotation เท่านั้น |
| `STATUS_OK (0,210,90)` | `TEXT_INVERSE (20,22,30)` | 7.1:1 ✅ | ค่าบนพื้นเขียว |
| `STATUS_ERROR (240,70,70)` | `TEXT_INVERSE` | 4.8:1 ✅ | ค่าบนพื้นแดง |

> ⚠️ `TEXT_DIM` มี contrast 3.9:1 ต่ำกว่า WCAG AA (4.5:1) — ใช้ได้เฉพาะ unit
> ที่ไม่ใช่ข้อมูลสำคัญ (เช่น "km/h", "m", "rad")

### 3.3 Color Blindness
- อย่าใช้แดง/เขียวอย่างเดียวบอก status — เพิ่มไอคอนหรือตัวอักษร
- ใช้รูปทรงเสริม: ✅ ● = OK, ⚠️ ▲ = Warning, ❌ ✖ = Error
- ทดสอบกับ [Coblis](https://www.color-blindness.com/coblis-color-blindness-simulator/)

---

## 4. Layout Best Practices

### 4.1 Three-Column Layout (ปัจจุบันใช้แล้ว ✅)
```
┌──────────────────────────────────────────────────────────────────┐
│ HEADER (70px) — Title + Clock + LED strip                        │
├────────────┬──────────────────────────────┬────────────────────┤
│ LEFT (300) │ CENTER (flexible)            │ RIGHT (300)        │
│            │                              │                    │
│ Speedometer│ Camera View                  │ Status Panel       │
│ Pedals     │ (RGB + lane overlay)         │ (ADAS, MPC)        │
│ Steering   │                              │                    │
│            │ BEV View                     │ Lane Panel         │
│            │ (top-down + MPC path)        │ (CTE, conf)        │
│            │                              │                    │
│            │                              │ Alarm Panel        │
├────────────┴──────────────────────────────┴────────────────────┤
│ FOOTER (50px) — FPS + Frame count + Status                      │
└──────────────────────────────────────────────────────────────────┘
```

### 4.2 Fitts's Law — ขนาดและระยะ
- **Gauge หลัก (speed)**: รัศมี ≥ 80px — มองเห็นชัดใน peripheral vision
- **Gauge รอง (steer, pedals)**: รัศมี ≥ 50px
- **Critical alarm**: อยู่ใน central 30° of visual field (กลางจอ)
- **Touch target** (ถ้ามี): ≥ 44×44px (Apple HIG) หรือ ≥ 48×48dp (Material)

### 4.3 Information Hierarchy
| Priority | ข้อมูล | ตำแหน่ง | ขนาด |
|---|---|---|---|
| **P0 Safety** | AEB, Lane Departure, Collision | กลางจอ + flashing | BIG_VALUE (48px) |
| **P1 Critical** | Speed, Steering, CTE | Left column | VALUE (28px) |
| **P2 Important** | Lane conf, MPC status, ADAS | Right column | LABEL (18px) |
| **P3 Diagnostic** | FPS, frame count, solver time | Footer | TINY (10px) |

---

## 5. Gauge Design Best Practices

### 5.1 Speedometer
- **270° sweep** (7 นาฬิกา → 5 นาฬิกา) — มาตรฐาน automotive ✅
- **Color zones**: เขียว (0–100) / เหลือง (100–130) / แดง (130+) ✅
- **Digital readout**: ตัวเลขดิจิทัลขนาดใหญ่ใต้ gauge ✅
- **Target marker**: จุดสีฟ้าบน ring ✅
- **เพิ่ม**: tick marks ทุก 20 km/h + label ทุก 40 km/h

### 5.2 Steering Indicator
- **Horizontal bar** -1.0 (ซ้าย) → +1.0 (ขวา) ✅
- **Center mark**: เส้นแนวตั้งที่ 0 ✅
- **เพิ่ม**: แสดงมุมเลี้ยวเป็นองศา (±38° สำหรับ Tesla Model 3)
- **เพิ่ม**: color zone เขียว (<0.3) / เหลือง (0.3–0.5) / แดง (>0.5)

### 5.3 CTE (Cross-Track Error)
- **Horizontal bar** -2m → +2m ✅
- **Color-coded**: เขียว (<0.5m) / เหลือง (0.5–1.0m) / แดง (>1.0m) ✅
- **เพิ่ม**: แสดงค่าเป็นเมตรดิจิทัลขนาดใหญ่
- **เพิ่ม**: เส้นแบ่ง lane boundary ที่ ±1.75m (lane half-width)

### 5.4 Lane Confidence
- **Semicircular gauge** 0–100% ✅
- **Color threshold**: เขียว (>70%) / เหลือง (40–70%) / แดง (<40%) ✅
- **เพิ่ม**: แสดง "LANE LOST" ขนาดใหญ่เมื่อ conf < 20%

### 5.5 Lane Health LEDs (P1–P5)
- **5 LEDs** สำหรับ phase status ✅
- **Glow effect** สำหรับ OK ✅
- **เพิ่ม**: tooltip อธิบายแต่ละ phase เมื่อ hover (ถ้ามี mouse)
- **เพิ่ม**: แสดง phase ที่ fail เป็นตัวอักษร (เช่น "P3 FAIL: polyfit")

---

## 6. Animation & Smoothness

### 6.1 ที่ควร animate
- **Needle movement**: ใช้ `SmoothValue` (EMA) เพื่อลด jitter ✅
- **Alarm flash**: 1.5 Hz pulse (ไม่เร็วกว่า 3 Hz — อันตรายกับผู้ป่วยลมชัก) ✅
- **Confidence bar**: smooth transition 0.3s ✅

### 6.2 ที่ห้าม animate
- **ตัวเลขดิจิทัล**: แสดงค่าจริงทันที ห้าม fade/scroll
- **Alarm text**: ห้าม slide-in ต้องปรากฏทันที
- **Lane status**: เปลี่ยนสีทันทีเมื่อ status เปลี่ยน

### 6.3 Frame Rate
- **Target**: 30 FPS สำหรับ dashboard (ไม่ต้อง 60 FPS)
- **Gauge update rate**: 20 Hz (ทุก 50ms) — ตาด้านมนุษย์
- **Alarm flash**: คำนวณจาก real time ไม่ใช่ frame count (เพื่อให้คงที่)

---

## 7. Event Timeline / Alarm List

### 7.1 SCADA-style Alarm List (ปัจจุบันมีใน `event_timeline.py` ✅)
```
┌─────────────────────────────────────────────────────────┐
│ ⚠️ 2 UNACK ALARMS                          [ACK ALL]    │  ← Banner
├─────────────────────────────────────────────────────────┤
│ Time     │ Severity │ Source    │ Message              │
│ 14:23:05 │ CRITICAL │ AEB       │ TTC=0.3s BRAKE!      │
│ 14:23:01 │ WARNING  │ LDW       │ Lane departure left  │
│ 14:22:45 │ INFO     │ TSR       │ Speed limit: 60 km/h │
├─────────────────────────────────────────────────────────┤
│ Total: 12 │ Critical: 1 │ Warning: 4 │ Info: 7         │  ← Stats
└─────────────────────────────────────────────────────────┘
```

### 7.2 Best Practices
- **Newest at top** (factory style) ✅
- **Color row tint** ตาม severity ✅
- **Acknowledge**: คลิกหรือกดปุ่มเพื่อ ack
- **Filter**: กรองตาม severity (Critical/Warning/Info)
- **Sound**: เสียง beep สำหรับ critical (optional)
- **Persistence**: เก็บ alarm history ใน `BehaviorLogger`

---

## 8. Performance Best Practices

### 8.1 Surface Caching
```python
# ✅ ดี — สร้าง surface ครั้งเดียว ใช้ซ้ำ
self.hmi_surface = pygame.Surface((DASH_W, BOTTOM_H))

# ❌ ไม่ดี — สร้าง surface ใหม่ทุก frame
def render(self):
    surf = pygame.Surface((1280, 400))  # ช้า!
```

### 8.2 Font Caching
```python
# ✅ ดี — cache font ใน HmiTheme._font_cache
font = theme.get_font(28, bold=True)

# ❌ ไม่ดี — สร้าง font ใหม่ทุก frame
font = pygame.font.Font(None, 28)  # ช้ามาก!
```

### 8.3 Draw Call Optimization
- **Batch draw**: วาดทุก gauge ลง `hmi_surface` ก่อน แล้วค่อย `blit` ทีเดียว ✅
- **Avoid per-pixel**: ใช้ `pygame.draw.rect/circle/line` ไม่ใช้ `set_at()`
- **Dirty rect**: ถ้าเปลี่ยนแค่บางส่วน ใช้ `update(rects)` ไม่ใช้ `flip()`

### 8.4 Target Performance
| Component | Budget | ปัจจุบัน |
|---|---|---|
| Gauge rendering | ≤ 5ms | ~3ms ✅ |
| Event timeline | ≤ 3ms | ~2ms ✅ |
| Camera overlay | ≤ 8ms | ~6ms ✅ |
| BEV rendering | ≤ 5ms | ~4ms ✅ |
| **Total GUI** | ≤ 20ms | ~15ms ✅ |

---

## 9. Accessibility

### 9.1 Color Blindness
- ใช้ **รูปทรงเสริม**: ● OK, ▲ Warning, ✖ Error (ไม่ใช้สีอย่างเดียว)
- ทดสอบกับ deuteranopia (แดง-เขียว พบบ่อยสุด 8% ชาย)

### 9.2 Font Size
- **Minimum**: 14px (`HmiFonts.SMALL`) สำหรับ body text
- **Recommended**: 18px (`HmiFonts.LABEL`) สำหรับ label
- **Large**: 28px (`HmiFonts.VALUE`) สำหรับค่าที่อ่านขณะขับ

### 9.3 Contrast
- ทำตาม WCAG AA: contrast ≥ 4.5:1 สำหรับ text ปกติ
- `TEXT_DIM` (3.9:1) ใช้ได้เฉพาะ unit/annotation — ไม่ใช่ข้อมูลสำคัญ

---

## 10. Testing HMI

### 10.1 Unit Test แต่ละ Gauge
```python
# tests/unit/test_hmi_gauges.py
class TestSpeedometer:
    def test_draw_with_pygame(self):
        """วาด gauge ลง surface ไม่ crash."""
        import pygame
        pygame.init()
        surf = pygame.Surface((200, 200))
        renderer = HmiGaugeRenderer()
        renderer.draw_speedometer(surf, (100, 100), 80, 50.0, 30.0)
        # ตรวจว่ามี pixel ที่ไม่ใช่สีพื้น (วาดแล้ว)
        assert surf.get_at((100, 100)) != (0, 0, 0)

    def test_draw_without_pygame(self):
        """ไม่ crash ถ้า pygame ไม่ init."""
        renderer = HmiGaugeRenderer()
        renderer.draw_speedometer(None, (100, 100), 80, 50.0)
        # ไม่ crash = ผ่าน
```

### 10.2 Visual Regression Test
```python
def test_speedometer_visual(self):
    """เปรียบเทียบภาพกับ baseline."""
    surf = pygame.Surface((200, 200))
    renderer.draw_speedometer(surf, (100, 100), 80, 50.0)
    # บันทึก baseline ครั้งแรก หลังจากนั้นเปรียบเทียบ
    baseline = pygame.image.load("tests/baseline/speedo_50kmh.png")
    assert compare_surfaces(surf, baseline, threshold=0.95)
```

### 10.3 Performance Test
```python
def test_render_under_20ms(self):
    """Gauge rendering ต้องเสร็จภายใน 20ms."""
    import time
    surf = pygame.Surface((1280, 400))
    renderer = HmiGaugeRenderer()
    frame_state = make_test_frame_state()
    start = time.perf_counter()
    renderer.render(surf, frame_state, 30.0, 30.0)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms < 20.0, f"Render took {elapsed_ms:.1f}ms"
```

---

## 11. Checklist สำหรับเพิ่ม Gauge ใหม่

- [ ] สร้างไฟล์ใน `src/gui/hmi/gauges/<name>.py`
- [ ] ใช้สีจาก `HmiColors` (ห้าม raw RGB)
- [ ] ใช้ font จาก `HmiFonts` (ห้ามสร้าง font ใหม่)
- [ ] ใช้ layout จาก `HmiLayout` (ห้าม magic numbers)
- [ ] เช็ค `_pygame_ok()` ก่อนวาด
- [ ] รับ `surface, rect/center, value` เป็น parameter
- [ ] Degrade gracefully (return ถ้า pygame ไม่ init)
- [ ] เขียน unit test
- [ ] เขียน docstring อธิบาย parameter + return
- [ ] ทดสอบ contrast ratio ของ text
- [ ] เพิ่มเข้า `HmiGaugeRenderer.render()` entry point

---

## 12. อ้างอิง

- **ISA 101**: "Human Machine Interfaces for Process Automation Manufacturing Systems"
- **ISO 15005**: "Road vehicles — Ergonomic aspects of transport information and control systems"
- **ISO 15006**: "Specifications and compliance procedures for in-vehicle visual displays"
- **WCAG 2.1**: "Web Content Accessibility Guidelines" (contrast ratio)
- **NHTSA**: "Visual-Manual Driver Distraction Guidelines"
- **Tesla UI**: อ้างอิงสไตล์ minimal + large typography

---

*เอกสารนี้ควรอัปเดตเมื่อมีการเปลี่ยนแปลง HMI architecture หรือเพิ่ม gauge ใหม่*
