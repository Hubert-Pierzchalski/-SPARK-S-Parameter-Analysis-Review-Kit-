# SPARK — Open Questions for the Product Owner
These open questions from [SPEC.md](SPEC.md) (section 7) are currently using the defaults listed below and can be updated once confirmed by the PO.
## Backlog / Product Owner Questions
1. **S21 normalisation reference (Story 8)**
   - **Question:** S21 normalisation reference: mean of the first 5 points (20–120 MHz). OK?
   - **Current default:** Mean dB value of the first 5 frequency points (configurable N, default N = 5).
   - **PO answer:** _Pending_
2. **Method B bandwidth model (Story 9)**
   - **Question:** Method B model: two-pole laser response with a parasitic pole ($H(f) = C \cdot \frac{f_r^2}{f_r^2 - f^2 + j f \gamma / (2\pi)} \cdot \frac{1}{1 + j f / f_p}$). OK, or another model?
   - **Current default:** Two-pole small-signal laser response with a parasitic pole.
   - **PO answer:** _Pending_
3. **Additional trend parameters (Story 12)**
   - **Question:** Besides $f_{-3\text{dB}}$, which parameters should be available in trend plots (e.g., $\operatorname{Re}(Z)$ or $|S_{11}|$ at a chosen frequency)?
   - **Current default:** Start with $f_{-3\text{dB}}$ (Method A and Method B).
   - **PO answer:** _Pending_
4. **Duplicate currents with differing suffixes in `set_1/` (Stories 3, 12, 13)**
   - **Question:** In `set_1/`, 11 files share a current with another file and differ only by an extra suffix (`-15dBm_1`, `-15dBm_2`). In trend plots: show every file as its own point, average per current, or keep only one?
   - **Current default:** Keep all files separate and plot every file as its own point (no silent averaging or dropping).
   - **PO answer:** _Pending_
5. **PDF report layout (Story 14)**
   - **Question:** Preferred PDF report layout: one page per temperature, or plots only?
   - **Current default:** Plots plus a summary report page (file list, labels, $Z_0$, smoothing settings, fit models and coefficients, $I_{\text{th}}$ table, date, and app version).
   - **PO answer:** _Pending_
6. **Complex-plane curve rendering style (Story 6)**
   - **Question:** The reference plot `complex_planeZ_3581_2_VG1_23_99.pdf` uses dots only, while many measurements overlaid at once may reduce visibility. Should the complex-plane view include a display option to switch between **dots only**, **lines only**, and **lines + dots**?
   - **Current default:** Thin lines + dots.
   - **PO answer:** _Pending_
---
## Resolved Setup / Scope Items (M1)
 - **None**