"""Static wiring checks for the single-page UI in web/."""
import re
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
SCRIPTS = ("stretch.js", "app.js", "review.js", "survey.js", "calib_inspect.js")
# Element IDs the UI exposed before the redesign; app.js and users' muscle memory depend on them.
LEGACY_IDS = """
engine-label version demo-button scan-button scan-output-button resume-button stop-button archive-button
calibrate-button workflow-help workflow-next overview scan-state root-path output-path workflow-mode
exoplanet-test-button variable-test-button dso-test-button archive-path archive-on-complete dark-count flat-count
dark-flat-count light-count wcs-count job-title job-chip progress-fill progress-label reference-stage-label frames
integration-total integration-body manifest-total manifest-body calibration-chip use-darks use-flats use-dark-flats
verbose-log correction-status product-dark product-flat product-calibrated product-aligned reference-product-label
product-stack product-rms imaging-product-label product-imaging product-archive imaging-preview-panel imaging-preview
quality quality-chip quality-summary keep-flagged reject-flagged reference-method-label stack-method finalize-review
quality-status quality-body quality-ai-panel quality-ai-status quality-ai-train scout-panel scout-chip vetting-summary
selection-role variability-view noise-map-button scout-button clear-selections stack-preview variability-map-title
rms-preview rms-overlay rms-tooltip candidate-list selection-status pipeline science-source-panel targets comparisons
measurement-panel aperture annulus-inner annulus-outer solver detrend-method-field detrend-method detrend-degree-field
detrend-degree aperture-recommendation apply-aperture-recommendation solve-wcs align diagnostics photometry-readiness
photometry-button catalog-panel catalog-position catalog-links batch-chip batch-name batch-time batch-memory batch-cpus
batch-partition batch-export batch-submit batch-status batch-preview logs plot-time-axis quicklook-quantity quicklook
plot-view-status meridian-note noise-floor-summary lightcurve-ai-summary results target-result-select report-select
csv-link summary-image diagnostic-image aavso-panel aavso-observer aavso-target aavso-chart aavso-input-filter
aavso-filter aavso-gain aavso-limit aavso-scatter aavso-comparisons aavso-check aavso-confirm aavso-export aavso-status
aavso-links light-curve-analysis periodogram-chip photometry-csv-select analysis-flux analysis-filter periodogram-method
periodogram-button aas-plot-button periodogram-image periodogram-summary aas-plot-image aas-plot-summary survey
survey-state survey-input survey-output survey-frames survey-gap survey-quiet survey-snr survey-solver survey-catalog
survey-band survey-gain survey-astrometry survey-observer-code survey-calibration survey-catalog-checks survey-r2-enabled
survey-r2-endpoint survey-r2-bucket survey-r2-prefix survey-cloud-status survey-references survey-reviewed-paths
survey-reference-reviewed survey-build-reference survey-equipment survey-settle survey-poll survey-save survey-scan
survey-process survey-start survey-stop survey-status survey-pending survey-results
period-search-options period-verdict period-links finder-image finder-summary transit-options transit-planet
transit-lookup transit-period transit-t0 transit-t14 transit-depth transit-ars transit-b transit-rstar transit-u1
transit-u2 transit-baseline transit-airmass transit-decorrelate transit-exclude-sky transit-lookup-status
imaging-view imaging-view-field dso-process-panel proc-crop proc-background proc-color proc-ha proc-lrgb proc-noise
proc-sharpen proc-stars proc-scnr proc-run proc-status
proc-deconv proc-deconv-iter proc-starless proc-halo proc-star-colour stack-drizzle stack-pixfrac
""".split()


class UiStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = (WEB / "index.html").read_text(encoding="utf-8")
        cls.ids = re.findall(r'\bid="([^"]+)"', cls.index)

    def test_ids_are_unique(self):
        duplicates = sorted({item for item in self.ids if self.ids.count(item) > 1})
        self.assertEqual(duplicates, [])

    def test_legacy_ids_are_kept(self):
        missing = [item for item in LEGACY_IDS if item not in self.ids]
        self.assertEqual(missing, [])

    def test_every_script_id_lookup_exists_in_the_page(self):
        known = set(self.ids)
        for name in SCRIPTS:
            source = (WEB / name).read_text(encoding="utf-8")
            used = set(re.findall(r'\$\("([a-z0-9-]+)"\)', source))
            used |= set(re.findall(r"getElementById\('([a-z0-9-]+)'\)", source))
            used |= set(re.findall(r'getElementById\("([a-z0-9-]+)"\)', source))
            used |= set(re.findall(r'\bel\("([a-z0-9-]+)"\)', source))  # calib_inspect.js
            # survey.js maps settings to inputs in a table rather than with $().
            used |= set(re.findall(r'\["(survey-[a-z0-9-]+)"', source))
            missing = sorted(used - known)
            self.assertEqual(missing, [], f"{name} refers to missing element ids")

    def test_scripts_are_loaded_in_dependency_order(self):
        order = [self.index.find(f'src="/{name}"') for name in SCRIPTS]
        self.assertTrue(all(position > 0 for position in order), order)
        self.assertEqual(order, sorted(order))

    def test_theme_tokens_cover_light_and_dark(self):
        css = (WEB / "styles.css").read_text(encoding="utf-8")
        self.assertIn("@media (prefers-color-scheme: dark)", css)
        self.assertIn(':root:not([data-theme="light"])', css)
        self.assertIn(':root[data-theme="dark"]', css)
        self.assertNotIn("min-width: 1180px", css)


if __name__ == "__main__":
    unittest.main()
