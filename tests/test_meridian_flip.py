from pathlib import Path
import tempfile
import unittest

import numpy as np
from astropy.io import fits

from neon_photometry.alignment import (
    ALIGNMENT_VERSION, FrameAlignment, apply_alignment, estimate_alignment,
    select_reference_index,
)
from neon_photometry.models import CalibrationConfig, PipelineConfig, StarPosition
from neon_photometry.photometry import aperture_photometry
from neon_photometry.pipeline import run_aligned_photometry, run_pipeline, _apply_exoplanet_detrending
from neon_photometry.preprocessing import run_calibration_pipeline, resume_calibration_products


SHAPE = (180, 240)
POINTS = np.array([[40, 48], [91, 34], [176, 61], [60, 118], [129, 136], [202, 125], [134, 75], [185, 156]])
FLUXES = np.array([22000, 28000, 20000, 18000, 24000, 17000, 21000, 19000])


def image_from_positions(points=POINTS, fluxes=FLUXES):
    yy, xx = np.indices(SHAPE)
    image = np.full(SHAPE, 300., dtype=float)
    for (x, y), flux in zip(points, fluxes):
        image += flux/(2*np.pi*1.5**2)*np.exp(-((xx-x)**2+(yy-y)**2)/(2*1.5**2))
    return image.astype(np.float32)


def moved_image(flip, angle, shift):
    # Generate stars analytically in detector coordinates, independent of image resampling.
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    center = (np.array(SHAPE[::-1])-1)/2
    detector = (POINTS-center-np.asarray(shift)) @ rotation + center
    if flip:
        detector = np.array(SHAPE[::-1])-1-detector
    return image_from_positions(detector), detector


class MeridianFlipTest(unittest.TestCase):
    def test_flip_with_residual_roll_and_inverse_detector_coordinates(self):
        for flip in (False, True):
            for angle in (-.55, 0, .65):
                with self.subTest(flip=flip, angle=angle):
                    moving, expected_detector = moved_image(flip, angle, (3.2,-2.1))
                    transform = estimate_alignment(image_from_positions(), moving)
                    self.assertTrue(transform.reliable)
                    self.assertEqual(transform.meridian_flipped, flip)
                    self.assertAlmostEqual(transform.rotation_deg, angle, delta=.08)
                    recovered = [transform.detector_position(x,y,SHAPE) for x,y in POINTS]
                    np.testing.assert_allclose(recovered,expected_detector,atol=.18)
                    aligned = apply_alignment(moving, transform)
                    # Independently measure both the aligned and original detector apertures.
                    for (x,y),(dx,dy) in zip(POINTS,expected_detector):
                        aligned_flux,_=aperture_photometry(aligned,StarPosition('S',x,y),6,9,13)
                        raw_flux,_=aperture_photometry(moving,StarPosition('S',dx,dy),6,9,13)
                        self.assertAlmostEqual(aligned_flux/raw_flux,1,delta=.01)
                    round_trip=FrameAlignment.from_header(transform.write_header(fits.Header()))
                    self.assertEqual(round_trip,transform)

    def test_camera_rotation_between_nights_beyond_two_degrees(self):
        # Re-mounting the camera between nights changed the sky angle by up to
        # ~8 degrees in real data; the old 0/180 +/- 2 degree search failed there.
        for flip in (False, True):
            for angle in (-7.7, 4.5, 12.0):
                with self.subTest(flip=flip, angle=angle):
                    moving, expected_detector = moved_image(flip, angle, (3.2, -2.1))
                    transform = estimate_alignment(image_from_positions(), moving)
                    self.assertTrue(transform.reliable)
                    self.assertEqual(transform.meridian_flipped, flip)
                    self.assertAlmostEqual(transform.rotation_deg, angle, delta=.08)
                    recovered = [transform.detector_position(x, y, SHAPE) for x, y in POINTS]
                    np.testing.assert_allclose(recovered, expected_detector, atol=.18)
                    round_trip = FrameAlignment.from_header(transform.write_header(fits.Header()))
                    self.assertEqual(round_trip, transform)

    def test_affine_model_absorbs_scale_and_shear_between_nights(self):
        shape = (360, 480)
        rng = np.random.default_rng(11)
        points = rng.uniform((25, 25), (455, 335), size=(60, 2))
        fluxes = rng.uniform(8000, 40000, 60)
        center = (np.array(shape[::-1]) - 1) / 2
        yy, xx = np.indices(shape)

        def render(positions):
            image = np.full(shape, 300.0)
            for (x, y), flux in zip(positions, fluxes):
                image += flux / (2*np.pi*1.4**2) * np.exp(-((xx-x)**2 + (yy-y)**2) / (2*1.4**2))
            return image.astype(np.float32)

        theta = np.deg2rad(7.0)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        distortion = np.array([[1.0016, 0.0009], [-0.0004, 0.9991]])  # focus/temperature scale + shear
        forward = rotation @ distortion          # detector (after flip) -> reference
        shift = np.array([4.3, -3.1])
        for flip in (False, True):
            with self.subTest(flip=flip):
                oriented = (points - center - shift) @ np.linalg.inv(forward).T + center
                detector = np.array(shape[::-1]) - 1 - oriented if flip else oriented
                transform = estimate_alignment(render(points), render(detector))
                self.assertTrue(transform.reliable)
                self.assertEqual(transform.meridian_flipped, flip)
                self.assertIsNotNone(transform.matrix)
                self.assertAlmostEqual(transform.rotation_deg, 7.0, delta=.05)
                recovered = [transform.detector_position(x, y, shape) for x, y in points]
                np.testing.assert_allclose(recovered, detector, atol=.08)
                self.assertEqual(FrameAlignment.from_header(transform.write_header(fits.Header())), transform)
                for interpolation in ("bilinear", "cubic"):
                    aligned = apply_alignment(render(detector), transform, interpolation=interpolation)
                    reference = render(points)
                    for (x, y) in points[:10]:
                        if 15 < x < shape[1]-15 and 15 < y < shape[0]-15:
                            measured, _ = aperture_photometry(aligned, StarPosition('S', x, y), 5, 8, 11)
                            expected, _ = aperture_photometry(reference, StarPosition('S', x, y), 5, 8, 11)
                            self.assertAlmostEqual(measured/expected, 1, delta=.02)

    def test_cubic_resampling_is_sharper_flux_preserving_and_clamped(self):
        moving, expected_detector = moved_image(True, 6.0, (3.2, -2.1))
        transform = estimate_alignment(image_from_positions(), moving)
        bilinear = apply_alignment(moving, transform)
        cubic = apply_alignment(moving, transform, interpolation="cubic")
        self.assertEqual(cubic.dtype, np.float32)
        np.testing.assert_array_equal(np.isnan(cubic)[20:-20, 20:-20], False)
        self.assertTrue(np.isnan(cubic).any())  # rotated-in corners stay blank
        for x, y in POINTS:
            stamp = (slice(int(y) - 2, int(y) + 3), slice(int(x) - 2, int(x) + 3))
            self.assertGreater(np.nanmax(cubic[stamp]), np.nanmax(bilinear[stamp]))  # less peak blur
            cubic_flux, _ = aperture_photometry(cubic, StarPosition('S', x, y), 6, 9, 13)
            linear_flux, _ = aperture_photometry(bilinear, StarPosition('S', x, y), 6, 9, 13)
            self.assertAlmostEqual(cubic_flux / linear_flux, 1, delta=.01)
        self.assertGreaterEqual(np.nanmin(cubic), np.nanmin(moving) - 1e-3)  # clamping: no negative ringing
        with self.assertRaises(ValueError):
            apply_alignment(moving, transform, interpolation="lanczos")

    def test_blank_aligned_border_does_not_create_registration_stars(self):
        moving, _ = moved_image(False, 6.0, (3.2, -2.1))
        moving[:, :30] = np.nan
        transform = estimate_alignment(image_from_positions(), moving)
        self.assertTrue(transform.reliable)
        self.assertAlmostEqual(transform.rotation_deg, 6.0, delta=.08)

    def test_exact_flip_preserves_pixels_and_blank_frame_is_ambiguous(self):
        source=np.arange(400,dtype=float).reshape(20,20)
        np.testing.assert_array_equal(apply_alignment(source,FrameAlignment(meridian_flipped=True)),source[::-1,::-1])
        self.assertFalse(estimate_alignment(image_from_positions(),np.full(SHAPE,300.)).reliable)

    def test_initial_wrong_field_is_not_used_as_reference(self):
        rng=np.random.default_rng(97)
        wrong=image_from_positions(rng.uniform((20,20),(220,160),size=POINTS.shape))
        sample=[wrong,image_from_positions(),moved_image(False,.1,(2,1))[0],
                moved_image(True,.55,(3,-2))[0],image_from_positions()]
        self.assertEqual(select_reference_index(iter(sample)),1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); paths=[]   # Windows CI's temp path is an 8.3 short name
            for i,image in enumerate(sample):
                p=root/f'light_{i}.fits';fits.writeto(p,image);paths.append(p)
            result=run_calibration_pipeline(CalibrationConfig([],[],paths,root/'out',solve_wcs=False),log=lambda _:None)
            self.assertEqual(Path(result['alignment_reference']),paths[1])
            self.assertFalse(result['frames'][0]['included'])
            self.assertTrue(all(row['included'] for row in result['frames'][1:]))

    def create_run(self, root):
        yy,xx=np.indices(SHAPE)
        response=1+.25*xx/(SHAPE[1]-1)
        header=fits.Header({'EXPTIME':4,'GAIN':100,'OFFSET':50,'FILTER':'Lum',
                            'CTYPE1':'RA---TAN','CTYPE2':'DEC--TAN','CRPIX1':120.,'CRPIX2':90.,
                            'CRVAL1':339.45,'CRVAL2':1.534,'CDELT1':-.001,'CDELT2':.001})
        dark,flat=root/'dark.fits',root/'flat.fits'
        fits.writeto(dark,np.full(SHAPE,100,dtype=np.float32),header)
        fits.writeto(flat,(100+10000*response).astype(np.float32),header)
        paths=[]
        for index,(flip,angle,shift) in enumerate(((False,0,(0,0)),(False,.1,(2,1)),(True,.55,(3,-2)),(True,.55,(3.5,-1.8)),(False,0,(1,-1)))):
            image,_=moved_image(flip,angle,shift)
            path=root/f'light_{index}.fits'
            h=header.copy();h['DATE-OBS']=f'2026-09-21T05:25:{index*10:02}'
            fits.writeto(path,(100+image*response).astype(np.float32),h)
            paths.append(path)
        return dark,flat,paths

    def test_calibration_recovery_and_photometry_follow_the_same_stars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dark,flat,lights=self.create_run(root)
            config=CalibrationConfig([dark],[flat],lights,root/'output',solve_wcs=False)
            result=run_calibration_pipeline(config,log=lambda _:None)
            frames=result['frames']
            self.assertEqual([f['meridian_flipped'] for f in frames],[False,False,True,True,False])
            self.assertTrue(all(f['included'] for f in frames))
            self.assertEqual(result['meridian_flip']['flipped_frames'],2)
            aligned=[Path(f['aligned']) for f in frames]
            recovered=resume_calibration_products(config.output_dir,log=lambda _:None)
            self.assertEqual([f['meridian_flipped'] for f in recovered['frames']],[False,False,True,True,False])
            # Emulate an old, incorrectly aligned post-flip checkpoint. It must be rebuilt.
            with fits.open(aligned[2],mode='update',memmap=False) as hd:
                del hd[0].header['ALNVER']
                hd[0].data[:]=fits.getdata(Path(frames[2]['calibrated']))
            with self.assertRaisesRegex(ValueError,'Execute Calibration'):
                resume_calibration_products(config.output_dir,log=lambda _:None)
            corrected=run_calibration_pipeline(config,log=lambda _:None)
            self.assertEqual(fits.getheader(aligned[2])['ALNVER'],ALIGNMENT_VERSION)
            target=StarPosition('TARGET',40,48)
            comps=[StarPosition('COMP',91,34)]
            phot=PipelineConfig([],[],aligned,config.output_dir,target,comparisons=comps,
                                aperture_radius=6,annulus_inner=9,annulus_outer=13,
                                solve_wcs=False,generate_diagnostics=False)
            measured=run_aligned_photometry(phot,log=lambda _:None)
            rows=measured['measurements']
            self.assertEqual([m['meridian_segment'] for m in rows],[0,0,1,1,2])
            self.assertEqual([m['meridian_flipped'] for m in rows],[False,False,True,True,False])
            values=np.array([m['relative_aperture_flux'] for m in rows])
            np.testing.assert_allclose(values,22000/28000,rtol=.015)
            self.assertFalse(measured['meridian_flip']['offset_correction_applied'])
            # Also check the direct/CLI workflow, not just the preview workflow.
            phot.darks=[dark];phot.flats=[flat];phot.lights=lights;phot.output_dir=root/'direct'
            direct=run_pipeline(phot,log=lambda _:None)
            self.assertEqual([m['meridian_flipped'] for m in direct['measurements']],[False,False,True,True,False])
            np.testing.assert_allclose([m['relative_aperture_flux'] for m in direct['measurements']],22000/28000,rtol=.015)

    def test_transit_detrending_does_not_remove_a_flip_step(self):
        from neon_photometry.models import PhotometryMeasurement
        from dataclasses import fields
        data={field.name:0.0 for field in fields(PhotometryMeasurement) if field.default is __import__('dataclasses').MISSING}
        measurements=[PhotometryMeasurement(**data,meridian_flipped=flip) for flip in (False,True)]
        measurements[0].relative_aperture_flux=1.0
        measurements[1].relative_aperture_flux=.98
        details=_apply_exoplanet_detrending(measurements,'polynomial')
        self.assertEqual(details['method'],'none')
        self.assertEqual([m.relative_aperture_flux for m in measurements],[1.0,.98])
        self.assertTrue(all(m.relative_aperture_detrended_flux is None for m in measurements))


if __name__=='__main__':unittest.main()
