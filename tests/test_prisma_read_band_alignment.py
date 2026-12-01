"""Exercise PRISMA L1 band identity with synthetic DN, CW and FWHM for each detector."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from scripts.satellites.prisma_utils import prisma_read


class PrismaReadBandAlignmentTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "synthetic_l1.he5"

    def write_scene(self, interior_gaps=False):
        """Create a rectangular swath with the native spectral dimensions of a PRISMA L1."""
        lines, detectors = 3, 4
        pixel = np.arange(lines * detectors).reshape(lines, detectors)
        detector = np.arange(detectors, dtype=np.float32)[:, None]
        expected = {}
        with h5py.File(self.path, "w") as f:
            swath = f.create_group("HDFEOS/SWATHS/PRS_L1_HCO")
            for name, n, disabled, first, high, low in (
                ("Vnir", 66, [0, 1, 2], 99, 980, 400),
                ("Swir", 173, [171, 172], 81, 2500, 940),
            ):
                flags = np.ones(n, dtype=np.uint8)
                if interior_gaps:
                    disabled = [0, 4, 60] if name == "Vnir" else [8, 147]
                flags[disabled] = 0
                enabled = np.flatnonzero(flags)
                # The sentinel values and reference metadata belong to native cube bands.
                dn = 1000 + 20 * np.arange(n)[None, :, None] + pixel[:, None, :]
                dn[:, disabled, :] = 0
                swath[f"Data Fields/{name.upper()}_Cube"] = dn.astype(np.uint16)
                for geo in ("Latitude", "Longitude"):
                    swath[f"Geolocation Fields/{geo}_{name.upper()}"] = pixel.astype(np.float32)
                f.attrs[f"Offset_{name}"] = np.float32(2)
                f.attrs[f"ScaleFactor_{name}"] = np.float32(4)
                f.attrs[f"List_Cw_{name}_Flags"] = flags
                centres = np.linspace(high, low, n, dtype=np.float32)
                f.attrs[f"List_Cw_{name}"] = np.where(flags, centres, 0.0)
                detector_cw = centres[None, :] + detector / 8
                detector_width = 6 + np.arange(n)[None, :] / 4 + detector / 16
                columns = first + np.arange(enabled.size)
                if interior_gaps:
                    columns[enabled.size // 2:] += 1
                for key, parameter in (("Cw", detector_cw), ("Fwhm", detector_width)):
                    matrix = np.zeros((detectors, 256), dtype=np.float32)
                    matrix[:, columns] = parameter[:, enabled]
                    f[f"KDP_AUX/{key}_{name}_Matrix"] = matrix
                order = enabled[np.argsort(centres[enabled])]
                # Output (detector, reversed line, band). Calibration includes the unit conversion.
                oriented = dn[::-1, :, :].transpose(2, 0, 1)
                expected[name] = ((oriented[:, :, order] / 4 - 2) * 0.1,
                                  detector_cw[:, order], detector_width[:, order])
        return expected

    def check_alignment(self, interior_gaps):
        expected = self.write_scene(interior_gaps)
        cube, centres, widths, *_ = prisma_read(self.path)
        begin = 0
        for name, (radiance, cw, fwhm) in expected.items():
            end = begin + radiance.shape[2]
            with self.subTest(spectrometer=name):
                np.testing.assert_allclose(cube[:, :, begin:end], radiance,
                                           rtol=1e-6, atol=1e-6, err_msg="native DN identity")
                np.testing.assert_array_equal(centres[:, begin:end], cw,
                                              err_msg="detector CW identity")
                np.testing.assert_array_equal(widths[:, begin:end], fwhm,
                                              err_msg="detector FWHM identity")
            begin = end
        self.assertEqual((cube.shape[2], centres.shape[1], widths.shape[1]), (begin,) * 3)

    def test_product_layout_preserves_native_calibration(self):
        self.check_alignment(interior_gaps=False)

    def test_interior_disabled_bands_and_calibration_gaps(self):
        self.check_alignment(interior_gaps=True)

    def test_flag_vector_length_must_match_cube(self):
        self.write_scene()
        with h5py.File(self.path, "r+") as f:
            key = "List_Cw_Swir_Flags"
            f.attrs[key] = f.attrs[key][:-1]  # Count of enabled bands is still correct.
        with self.assertRaises(ValueError):
            prisma_read(self.path)

    def test_enabled_count_must_match_calibration(self):
        self.write_scene()
        with h5py.File(self.path, "r+") as f:
            flags = f.attrs["List_Cw_Swir_Flags"]
            flags[7] = 0
            f.attrs["List_Cw_Swir_Flags"] = flags
        with self.assertRaises(ValueError):
            prisma_read(self.path)

    def test_cw_and_fwhm_support_must_agree(self):
        self.write_scene()
        with h5py.File(self.path, "r+") as f:
            width = f["KDP_AUX/Fwhm_Swir_Matrix"]
            width[:, 252] = width[:, 81]
            width[:, 81] = 0  # Move a column, preserving its count.
        with self.assertRaises(ValueError):
            prisma_read(self.path)

    def test_matrix_shape_must_match(self):
        self.write_scene()
        with h5py.File(self.path, "r+") as f:
            key = "KDP_AUX/Fwhm_Swir_Matrix"
            short = f[key][:, :-1]  # Remove only an unused column.
            del f[key]
            f[key] = short
        with self.assertRaises(ValueError):
            prisma_read(self.path)


if __name__ == "__main__":
    unittest.main()
