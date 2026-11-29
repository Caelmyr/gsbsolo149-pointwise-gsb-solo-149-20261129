# RakingLedger

RakingLedger is a local image workbench for engraved and stamped surfaces. It compares original raking-light photographs, reads opposed illumination, fits local surface tilt under controlled lighting, and records profiles and original evidence for inspection.

## Run locally

Run `docker compose up --build -d` and open [RakingLedger on port 8193](http://127.0.0.1:8193/). The service binds to the workstation and keeps photos and findings in an isolated data volume. `docker compose stop` leaves the volume intact. Set `RAKINGLEDGER_PORT` to choose another host port.

For a standalone run, install the locked Python 3.11 dependencies and run `python -m rakingledger.web` with `RAKINGLEDGER_DATA` set to a writable directory. The service exposes `/health`.

## Examine a plate

- Open **Plate RL-08** for five explicitly synthetic source frames. The four raking views show the same manufactured engraving under different lamps. The diffuse frame includes its original color and simulated pits and patina.
- For a paired response or light-axis profile, select two already aligned original images under opposite recorded lamps. Mark the area or a straight section along the lamp axis. Orientation estimates use at least three available light directions.
- Review the original support for a spot, save the finding, compare it with its source inputs, and prepare a PDF or verifiable exchange archive.

## Plan a three-foot grinding order

Open **Plate RL-14** for a synthetic embossed square-boss coupon with an opposed left/right raking pair (plus a post-trial pair) and use the **Grinding orders** tab.

- Each boss keeps a fixed reading point on its right-facing bevel. The workbench reads the signed opposed-light response there and classifies a boss as high (still to grind) when it reaches your positive response gate. Already-flat bosses read near zero, and a boss whose original reading is missing is held as unmeasured and is never ground.
- The three-foot equal-stroke head locks to a cell centre in one of four orientations; its feet land on the three corners of that cell's right triangle and the empty corner is recorded. Planning is an exact cover solved with Algorithm X: every high boss is ground exactly once, so no boss can be pressed low twice, and no flat or unmeasured cell is ever scheduled.
- Named retainer bosses are kept original whenever the remaining high bosses still admit a full cover. If a retainer cannot be kept, the order that finishes the plate while losing the fewest named originals is returned and each lost specimen is named explicitly. When no exact cover exists at all, no order is issued.
- Save the order with **Save finding** to record the adopted centres, orientations, empty corners and retained specimens. After a trial grind, select the saved order with a new same-grid raking pair and verify at the same points: scheduled bosses must fall inside your flat response band, retained originals must still reach the original positive gate, and misground, missed and unreadable bosses are listed separately. A verification with any of those is blocked from being marked verified.

Lamp azimuth is clockwise from image right and elevation is above the surface. The available input is single 8-bit PNG, TIFF, JPEG or WebP up to 18 MiB, up to 1024 pixels on either side and 750,000 pixels per frame. An optional separate mask marks actual source support. Opposed tilt and approximate relative cross-section heights assume aligned camera views, matched exposures and diffuse surface reflection. A dark spot can be caused by stain or shadow. The application does not claim absolute depth or a calibrated 3D reconstruction. [Woodham's photometric surface-orientation method](https://www.cs.ubc.ca/~woodham/papers/Woodham80c.pdf)
