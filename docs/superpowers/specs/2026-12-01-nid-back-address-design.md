# NID back side and address: design

Date: 2026-12-01. Size: small change.

## Intent

Let the user upload the back of the NID along with the front, and read the address from it, so address reading
can be compared across OCR engines like the other fields.

## Goals

- Two separate upload boxes, front (required) and back (optional), each with camera capture, and one
  **Extract data** button.
- Each selected engine reads both sides in one run: one result and one total time per engine.
- The address starts at the label ঠিকানা. Its lines are joined into one Bangla line, which ends before the
  blood group, place of birth, issue date or machine-readable (`I<BGD…`) lines.
- An **Address** row in the summary table, each engine's tab and the copied JSON. Correct values can be marked
  and scored like other fields.
- Each engine's tab also shows the back image and the text read from it.
- Without a back image the app behaves as before and the address is "not found".

## Non-goals

- Splitting the address into village, post office, upazila or district.
- Reading blood group or place of birth.
- Checking front fields against the machine-readable lines.
- One picture that contains both sides.

## Anti-goals

- A back image must not change what is read from the front.
- No photo or signature is cut from the back.

## Constraints

- The back must be uploaded upright (camera EXIF orientation is still applied). There is no reliable face to
  rotate it by.
- Reading two sides takes longer, most noticeably with the slower engines.
- Images stay in memory; nothing is written to disk.

## Approaches

1. **One request carrying both images (chosen).** The API returns one result per engine, with one timing and
   one memory figure.
2. **One request per side.** The browser would have to merge two results, timings and memory figures, and
   handle one side failing.

## How

- `POST /api/nid/extract` accepts an optional `back` file next to `image`.
- The back is read only for text, using each engine's passes that include Bangla.
- The API parses the address from the back text only.

## Left to the builder

Names of types and functions, the exact response shape, and layout details within the existing style.
