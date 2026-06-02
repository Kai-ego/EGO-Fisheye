# macOS Metal — acceptance verification

Goal: prove the Metal backend matches the Windows backends within tolerance (2/255),
without a Mac toolchain — render the same frame on both platforms and diff.

## A. Make the Windows reference (once, on the Windows machine, in Resolve)
1. Drop EGO Fisheye on a known test clip. Note EVERY parameter value (screenshot the panel).
2. Set a config that exercises all passes: Halo Strength > 0, CA > 0, Edge Blur > 0.
3. Render one frame as PNG to `tests/cross_backend/golden/windows_ref.png`.
   (Use the same backend you trust on Windows — CUDA or OpenCL; they already agree
   within 2/255 per the existing cross-backend check.)

## B. Build + install on the Mac
1. Download the `EGO_Fisheye_macOS` artifact zip from the GitHub Actions run
   (Actions tab → latest green run → Artifacts).
2. Unzip, run `install.command` (quit Resolve first; right-click > Open if Gatekeeper blocks it).
3. Launch Resolve Studio.

## C. Render the Metal frame + diff
1. Recreate the SAME clip + the SAME parameters (from the step-A screenshot).
2. GPU mode = Metal (Preferences > Memory and GPU). Render the same frame to
   `tests/cross_backend/golden/metal.png`.
3. Diff (on either machine that has python + numpy + pillow):
   `python tests/cross_backend/compare_backends.py --dir tests/cross_backend/golden`
   (rename the two PNGs to the names the script expects, or compare them directly).
   PASS = max channel diff <= 2/255.

## D. Visual sign-off (the human gate)
- Under YRGB Color Managed + HDR: outside the fisheye circle must be clean — no
  white blocks, no leaked content (this was the Windows v1.0 HDR fix; the Metal
  optics kernel carries the same coverage gate).
- Halo width and the synthesised ring look identical to the Windows render.

## Triage if it fails
- Whole frame black / garbage → a `setBytes`/`setBuffer` index in a `Run*_MT`
  disagrees with the kernel's `[[buffer(i)]]`. Re-check the index maps.
- Edge/rim differs slightly only → fast-math; the kernels already compile with
  `fastMathEnabled = NO`. If it persists, switch the ~5 trig calls to `precise::`.
- Circle-exterior corruption under HDR → the optics coverage gate; confirm the
  Optics kernel was transcribed verbatim (gate = (aa>0)?1:0; rgb *= gate).
