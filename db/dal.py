"""
db/dal.py — Data Access Layer for MPAAnalystDB (schema-verified against real DB).

All methods accept a sqlite3.Connection so they can participate in
the caller's transaction. Typical usage:

    from db.connection import DBConnection
    from db.dal import CalibrationDAL

    dal = CalibrationDAL()
    with DBConnection() as conn:
        elements = dal.get_all_elements(conn)
        mid = dal.upsert_matrix(conn, "Cr_Ni_Steels", base_id=1)
"""

import sqlite3
from typing import Optional


class CalibrationDAL:

    # ------------------------------------------------------------------ #
    #  READ — elements and instruments (pre-populated)                    #
    # ------------------------------------------------------------------ #

    def get_all_elements(self, conn: sqlite3.Connection) -> list:
        return conn.execute(
            "SELECT ElementID, EleSymbol, EleName, PixelColor "
            "FROM setElementInfo ORDER BY ElementID"
        ).fetchall()

    def get_element_by_symbol(self, conn: sqlite3.Connection, symbol: str):
        return conn.execute(
            "SELECT * FROM setElementInfo WHERE EleSymbol = ?", (symbol,)
        ).fetchone()

    def get_all_instruments(self, conn: sqlite3.Connection) -> list:
        return conn.execute("SELECT * FROM setInstrumentInfo").fetchall()

    # ------------------------------------------------------------------ #
    #  setBaseInfo                                                         #
    #  Columns: BaseSymbol, BaseID (PK), ShowBase, VariantID,            #
    #           IsActive, IsEnableForYCorrection, IsEnableARQCSettings   #
    # ------------------------------------------------------------------ #

    def get_base_list(self, conn: sqlite3.Connection) -> list:
        return conn.execute(
            "SELECT BaseID, BaseSymbol FROM setBaseInfo ORDER BY BaseID"
        ).fetchall()

    def get_base_by_symbol(self, conn: sqlite3.Connection, symbol: str):
        return conn.execute(
            "SELECT * FROM setBaseInfo WHERE BaseSymbol = ?", (symbol,)
        ).fetchone()

    def upsert_base(self, conn: sqlite3.Connection, symbol: str, _unused_name: str = "") -> int:
        """Insert base if not present, return BaseID."""
        conn.execute(
            "INSERT OR IGNORE INTO setBaseInfo (BaseSymbol, ShowBase, IsActive) "
            "VALUES (?, 'True', 'True')",
            (symbol,)
        )
        row = conn.execute(
            "SELECT BaseID FROM setBaseInfo WHERE BaseSymbol = ?", (symbol,)
        ).fetchone()
        return row["BaseID"]

    # ------------------------------------------------------------------ #
    #  setMatrixInfo                                                        #
    # ------------------------------------------------------------------ #

    def get_matrix_list(self, conn: sqlite3.Connection) -> list:
        return conn.execute(
            "SELECT * FROM setMatrixInfo ORDER BY MatrixId"
        ).fetchall()

    def get_matrix_by_name(self, conn: sqlite3.Connection, name: str):
        return conn.execute(
            "SELECT * FROM setMatrixInfo WHERE MatrixName = ?", (name,)
        ).fetchone()

    def upsert_matrix(self, conn: sqlite3.Connection,
                      name: str, base_id: int,
                      method_type: int = 0) -> int:
        conn.execute(
            """INSERT OR IGNORE INTO setMatrixInfo
               (MatrixName, BaseID, Show, IsTwoPointMethod, MethodType,
                IsActivate, MasterAlloy, IsDirectBaseAnalysis,
                IsSolInSolMatrix, ArgonFlowForMasterAlloy)
               VALUES (?, ?, 'True', 'False', ?, 'True',
                       'False', 'False', 'False', 'False')""",
            (name, base_id, method_type)
        )
        row = conn.execute(
            "SELECT MatrixId FROM setMatrixInfo WHERE MatrixName = ?", (name,)
        ).fetchone()
        return row["MatrixId"]

    # ------------------------------------------------------------------ #
    #  setCustomiseElements                                                #
    # ------------------------------------------------------------------ #

    def get_customise_elements(self, conn: sqlite3.Connection, matrix_id: int) -> list:
        return conn.execute(
            "SELECT * FROM setCustomiseElements WHERE MatrixId = ?", (matrix_id,)
        ).fetchall()

    def upsert_customise_element(self, conn: sqlite3.Connection,
                                  matrix_id: int, element_id: int,
                                  show: bool = True,
                                  is_pseudo: bool = False,
                                  is_sol_in_sol: bool = False):
        conn.execute(
            """INSERT OR IGNORE INTO setCustomiseElements
               (MatrixId, ElementId, Show, IsPseudoElement, IsSolInSol)
               VALUES (?, ?, ?, ?, ?)""",
            (matrix_id, element_id,
             str(show), str(is_pseudo), str(is_sol_in_sol))
        )

    # ------------------------------------------------------------------ #
    #  setMatrixBurnParameters                                             #
    #  Key columns: MatrixId, FlushTime, PreBurnTime, BurnTime,          #
    #    NoOfFrames, DarkFrames, PreBurnCurrent, PreBurnCurrentDuration,  #
    #    PreBurnFrequency, PreBurnVoltage, BurnCurrent, BurnFrequency,    #
    #    BurnVoltage, SettleTime, SparkNo, PreBurnInductor, BurnInductor  #
    # ------------------------------------------------------------------ #

    def get_burn_parameters(self, conn: sqlite3.Connection, matrix_id: int):
        return conn.execute(
            "SELECT * FROM setMatrixBurnParameters WHERE MatrixId = ?",
            (matrix_id,)
        ).fetchone()

    def upsert_burn_parameters(self, conn: sqlite3.Connection,
                                matrix_id: int, **params):
        """Insert or update burn parameters. kwargs keys = column names."""
        existing = self.get_burn_parameters(conn, matrix_id)
        if existing:
            if params:
                sets = ", ".join(f"{k} = ?" for k in params)
                conn.execute(
                    f"UPDATE setMatrixBurnParameters SET {sets} WHERE MatrixId = ?",
                    list(params.values()) + [matrix_id]
                )
        else:
            cols = ["MatrixId"] + list(params.keys())
            vals = [matrix_id] + list(params.values())
            ph   = ", ".join("?" * len(vals))
            conn.execute(
                f"INSERT INTO setMatrixBurnParameters ({', '.join(cols)}) VALUES ({ph})",
                vals
            )

    # ------------------------------------------------------------------ #
    #  calSampleMaster                                                     #
    #  Columns: MatrixId, SampleID (PK), SampleName, SUS                 #
    # ------------------------------------------------------------------ #

    def get_samples_for_matrix(self, conn: sqlite3.Connection, matrix_id: int) -> list:
        return conn.execute(
            "SELECT * FROM calSampleMaster WHERE MatrixId = ? ORDER BY SampleID",
            (matrix_id,)
        ).fetchall()

    def get_sus_samples(self, conn: sqlite3.Connection, matrix_id: int) -> list:
        return conn.execute(
            "SELECT * FROM calSampleMaster WHERE MatrixId = ? AND SUS = 'True'",
            (matrix_id,)
        ).fetchall()

    def get_crm_samples(self, conn: sqlite3.Connection, matrix_id: int) -> list:
        return conn.execute(
            "SELECT * FROM calSampleMaster WHERE MatrixId = ? AND SUS = 'False'",
            (matrix_id,)
        ).fetchall()

    def get_sample_by_name(self, conn: sqlite3.Connection,
                            matrix_id: int, name: str):
        return conn.execute(
            "SELECT * FROM calSampleMaster WHERE MatrixId = ? AND SampleName = ?",
            (matrix_id, name)
        ).fetchone()

    def upsert_sample(self, conn: sqlite3.Connection,
                       matrix_id: int, name: str, is_sus: bool) -> int:
        conn.execute(
            "INSERT OR IGNORE INTO calSampleMaster (MatrixId, SampleName, SUS) VALUES (?, ?, ?)",
            (matrix_id, name, str(is_sus))
        )
        row = conn.execute(
            "SELECT SampleID FROM calSampleMaster WHERE MatrixId = ? AND SampleName = ?",
            (matrix_id, name)
        ).fetchone()
        return row["SampleID"]

    def delete_sample(self, conn: sqlite3.Connection, sample_id: int):
        conn.execute("DELETE FROM calSampleMaster WHERE SampleID = ?", (sample_id,))

    def search_crm_by_name(self, conn: sqlite3.Connection, name: str) -> list:
        """
        Find all CRM entries (SUS='False') whose SampleName matches *name*
        case-insensitively.  Joins matrix and base tables so the caller
        gets BaseSymbol and MatrixName without extra queries.
        """
        return conn.execute(
            """
            SELECT sm.SampleID, sm.SampleName, sm.MatrixId,
                   mi.MatrixName, bi.BaseSymbol
            FROM   calSampleMaster sm
            JOIN   setMatrixInfo   mi ON mi.MatrixId = sm.MatrixId
            JOIN   setBaseInfo     bi ON bi.BaseID   = mi.BaseID
            WHERE  sm.SUS = 'False'
              AND  UPPER(sm.SampleName) = UPPER(?)
            ORDER  BY bi.BaseSymbol, mi.MatrixName
            """,
            (name,)
        ).fetchall()

    def get_all_crm_samples(self, conn: sqlite3.Connection) -> list:
        """All CRM samples across all matrices with base and matrix names."""
        return conn.execute(
            """
            SELECT sm.SampleID, sm.SampleName, sm.MatrixId,
                   mi.MatrixName, bi.BaseSymbol
            FROM   calSampleMaster sm
            JOIN   setMatrixInfo   mi ON mi.MatrixId = sm.MatrixId
            JOIN   setBaseInfo     bi ON bi.BaseID   = mi.BaseID
            WHERE  sm.SUS = 'False'
            ORDER  BY bi.BaseSymbol, mi.MatrixName, sm.SampleName
            """
        ).fetchall()

    # ------------------------------------------------------------------ #
    #  calSampleDetails                                                    #
    #  Columns: SampleID, ElementId, Conc, Mapped                        #
    # ------------------------------------------------------------------ #

    def get_sample_details(self, conn: sqlite3.Connection, sample_id: int) -> list:
        return conn.execute(
            "SELECT * FROM calSampleDetails WHERE SampleID = ?", (sample_id,)
        ).fetchall()

    def get_cert_details(self, conn: sqlite3.Connection, sample_id: int) -> list:
        """
        Certificate concentrations for *sample_id* joined with element info.
        Returns rows with: EleSymbol, EleName, Conc, Mapped
        Only rows where Conc is not NULL and > 0 are included.
        """
        return conn.execute(
            """
            SELECT ei.EleSymbol, ei.EleName,
                   sd.Conc, sd.Mapped
            FROM   calSampleDetails sd
            JOIN   setElementInfo   ei ON ei.ElementID = sd.ElementId
            WHERE  sd.SampleID = ?
              AND  sd.Conc IS NOT NULL
              AND  sd.Conc > 0
            ORDER  BY ei.EleSymbol
            """,
            (sample_id,)
        ).fetchall()

    def upsert_sample_detail(self, conn: sqlite3.Connection,
                              sample_id: int, element_id: int, conc: float,
                              mapped: str = "False"):
        conn.execute(
            """INSERT OR REPLACE INTO calSampleDetails
               (SampleID, ElementId, Conc, Mapped) VALUES (?, ?, ?, ?)""",
            (sample_id, element_id, conc, mapped)
        )

    # ------------------------------------------------------------------ #
    #  calData                                                             #
    #  Columns: ElementPixelID, SampleID, SparkNo, Intensity             #
    # ------------------------------------------------------------------ #

    def insert_cal_data(self, conn: sqlite3.Connection,
                         sample_id: int, element_pixel_id: int,
                         spark_no: int, intensity: float):
        conn.execute(
            "INSERT INTO calData (ElementPixelID, SampleID, SparkNo, Intensity) VALUES (?, ?, ?, ?)",
            (element_pixel_id, sample_id, spark_no, intensity)
        )

    def get_cal_data(self, conn: sqlite3.Connection,
                      sample_id: int, element_pixel_id: int) -> list:
        return conn.execute(
            "SELECT * FROM calData WHERE SampleID = ? AND ElementPixelID = ?",
            (sample_id, element_pixel_id)
        ).fetchall()

    def delete_cal_data_for_sample(self, conn: sqlite3.Connection, sample_id: int):
        conn.execute("DELETE FROM calData WHERE SampleID = ?", (sample_id,))

    # ------------------------------------------------------------------ #
    #  setElementPixelInfo                                                  #
    #  Columns: ElementPixelID (PK), ElementID, BaseID, WaveLength,       #
    #    PixelLocation, RangeMin, RangeMax, NoiseMin, NoiseMax,           #
    #    LocMin, LocMax, EnableProfile, EnableIntensity, PeakFindRange    #
    # NOTE: No CCDNo column — CCD derived from PixelLocation / 2048      #
    # ------------------------------------------------------------------ #

    def get_element_pixel_info(self, conn: sqlite3.Connection,
                                base_id: int, element_id: int):
        return conn.execute(
            "SELECT * FROM setElementPixelInfo WHERE BaseID = ? AND ElementID = ?",
            (base_id, element_id)
        ).fetchone()

    def get_element_pixel_list(self, conn: sqlite3.Connection, base_id: int) -> list:
        return conn.execute(
            "SELECT * FROM setElementPixelInfo WHERE BaseID = ?", (base_id,)
        ).fetchall()

    def get_base_element_map(self, conn: sqlite3.Connection) -> list:
        """
        Full Base → Element → Wavelength → Pixel hierarchy in one query.
        Returns rows with:
          BaseID, BaseSymbol, ElementID, EleSymbol, PixelColor,
          WaveLength, PixelLocation, RangeMin, RangeMax, PeakFindRange
        sorted by BaseID → EleSymbol → WaveLength.
        Returns empty list when setElementPixelInfo is not yet populated.
        """
        return conn.execute(
            """SELECT b.BaseID,
                      b.BaseSymbol,
                      ei.ElementID,
                      ei.EleSymbol,
                      ei.PixelColor,
                      epi.WaveLength,
                      epi.PixelLocation,
                      epi.RangeMin,
                      epi.RangeMax,
                      epi.PeakFindRange
               FROM setBaseInfo b
               JOIN setElementPixelInfo epi ON epi.BaseID = b.BaseID
               JOIN setElementInfo      ei  ON ei.ElementID = epi.ElementID
               ORDER BY b.BaseID, ei.EleSymbol, epi.WaveLength"""
        ).fetchall()

    def get_distinct_elements_for_base(self, conn: sqlite3.Connection,
                                       base_id: int) -> list:
        """
        Distinct elements that have pixel entries for *base_id*.
        Returns (ElementID, EleSymbol, PixelColor) sorted by symbol.
        """
        return conn.execute(
            """SELECT DISTINCT epi.ElementID, ei.EleSymbol, ei.PixelColor
               FROM setElementPixelInfo epi
               JOIN setElementInfo ei ON ei.ElementID = epi.ElementID
               WHERE epi.BaseID = ?
               ORDER BY ei.EleSymbol""",
            (base_id,)
        ).fetchall()

    def get_line_library(self, conn: sqlite3.Connection, base_id: int) -> list:
        """
        Full element line library for *base_id* from setElementPixelInfo.
        Returns EleSymbol, PixelColor, WaveLength, PixelLocation,
                RangeMin, RangeMax, PeakFindRange
        sorted by EleSymbol then WaveLength.
        """
        return conn.execute(
            """SELECT ei.EleSymbol,
                      ei.PixelColor,
                      epi.WaveLength,
                      epi.PixelLocation,
                      epi.RangeMin,
                      epi.RangeMax,
                      epi.PeakFindRange
               FROM setElementPixelInfo epi
               JOIN setElementInfo ei ON ei.ElementID = epi.ElementID
               WHERE epi.BaseID = ?
               ORDER BY ei.EleSymbol, epi.WaveLength""",
            (base_id,)
        ).fetchall()

    def get_pixel_tags_for_base(self, conn: sqlite3.Connection, base_id: int) -> list:
        """
        Return all element-pixel tags for *base_id*, joined with element symbols
        and PixelColor.
        Each row: ElementPixelID, ElementID, EleSymbol, PixelColor,
                  WaveLength, PixelLocation, RangeMin, RangeMax
        Sorted by PixelLocation ascending.
        """
        return conn.execute(
            """SELECT epi.ElementPixelID,
                      epi.ElementID,
                      ei.EleSymbol,
                      ei.PixelColor,
                      epi.WaveLength,
                      epi.PixelLocation,
                      epi.RangeMin,
                      epi.RangeMax
               FROM setElementPixelInfo epi
               JOIN setElementInfo ei ON ei.ElementID = epi.ElementID
               WHERE epi.BaseID = ?
               ORDER BY epi.PixelLocation""",
            (base_id,)
        ).fetchall()

    def upsert_element_pixel_info(self, conn: sqlite3.Connection,
                                   base_id: int, element_id: int,
                                   wavelength: float,
                                   pixel_loc: int,
                                   range_min: int,
                                   range_max: int,
                                   noise_min: int = 0,
                                   noise_max: int = 0) -> int:
        """Insert or update pixel location info, return ElementPixelID."""
        conn.execute(
            """INSERT OR IGNORE INTO setElementPixelInfo
               (ElementID, BaseID, WaveLength, PixelLocation,
                RangeMin, RangeMax, NoiseMin, NoiseMax)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (element_id, base_id, wavelength, pixel_loc,
             range_min, range_max, noise_min, noise_max)
        )
        row = conn.execute(
            "SELECT ElementPixelID FROM setElementPixelInfo WHERE BaseID = ? AND ElementID = ?",
            (base_id, element_id)
        ).fetchone()
        return row["ElementPixelID"]

    # ------------------------------------------------------------------ #
    #  calCurveEquation                                                    #
    #  Key columns: CurveID (PK), MatrixId, ElementPixelID,              #
    #    RefElementPixelID, EqnType, EqnCoef, ConcLow, ConcHigh,        #
    #    Active, IsDefault, CurveType                                     #
    # ------------------------------------------------------------------ #

    def get_curve_equation(self, conn: sqlite3.Connection, curve_id: int):
        return conn.execute(
            "SELECT * FROM calCurveEquation WHERE CurveID = ?", (curve_id,)
        ).fetchone()

    def get_curves_for_matrix_element(self, conn: sqlite3.Connection,
                                       matrix_id: int,
                                       element_pixel_id: int) -> list:
        return conn.execute(
            """SELECT * FROM calCurveEquation
               WHERE MatrixId = ? AND ElementPixelID = ?""",
            (matrix_id, element_pixel_id)
        ).fetchall()

    def upsert_curve_equation(self, conn: sqlite3.Connection,
                               matrix_id: int,
                               element_pixel_id: int,
                               ref_element_pixel_id: int,
                               eq_type: int,
                               coefficients_json: str,
                               conc_low: float = 0.0,
                               conc_high: float = 100.0,
                               rmse: float = 0.0) -> int:
        """Insert or replace a calibration curve equation. Returns CurveID."""
        # Check if curve already exists for this matrix+element
        existing = conn.execute(
            "SELECT CurveID FROM calCurveEquation WHERE MatrixId = ? AND ElementPixelID = ?",
            (matrix_id, element_pixel_id)
        ).fetchone()

        if existing:
            conn.execute(
                """UPDATE calCurveEquation
                   SET RefElementPixelID=?, EqnType=?, EqnCoef=?,
                       ConcLow=?, ConcHigh=?, Active='True'
                   WHERE CurveID=?""",
                (ref_element_pixel_id, eq_type, coefficients_json,
                 conc_low, conc_high, existing["CurveID"])
            )
            return existing["CurveID"]
        else:
            conn.execute(
                """INSERT INTO calCurveEquation
                   (MatrixId, ElementPixelID, RefElementPixelID, EqnType,
                    EqnCoef, ConcLow, ConcHigh, Active, IsDefault)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'True', 'True')""",
                (matrix_id, element_pixel_id, ref_element_pixel_id,
                 eq_type, coefficients_json, conc_low, conc_high)
            )
            row = conn.execute(
                "SELECT CurveID FROM calCurveEquation WHERE MatrixId=? AND ElementPixelID=?",
                (matrix_id, element_pixel_id)
            ).fetchone()
            return row["CurveID"]

    # ------------------------------------------------------------------ #
    #  calCurveDetails                                                     #
    #  Columns: CurveID, SampleID, SampleSelection, Conc, IR, ConcRatio  #
    # ------------------------------------------------------------------ #

    def get_curve_details(self, conn: sqlite3.Connection, curve_id: int) -> list:
        return conn.execute(
            "SELECT * FROM calCurveDetails WHERE CurveID = ? ORDER BY Conc",
            (curve_id,)
        ).fetchall()

    def insert_curve_detail(self, conn: sqlite3.Connection,
                             curve_id: int, sample_id: int,
                             sample_selection: int,
                             conc: float, ir: float, conc_ratio: float = 1.0):
        conn.execute(
            """INSERT INTO calCurveDetails
               (CurveID, SampleID, SampleSelection, Conc, IR, ConcRatio)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (curve_id, sample_id, sample_selection, conc, ir, conc_ratio)
        )

    def delete_curve_details(self, conn: sqlite3.Connection, curve_id: int):
        conn.execute("DELETE FROM calCurveDetails WHERE CurveID = ?", (curve_id,))

    # ------------------------------------------------------------------ #
    #  trnSTDTable                                                         #
    # ------------------------------------------------------------------ #

    def get_std_table(self, conn: sqlite3.Connection, matrix_id: int) -> list:
        return conn.execute(
            "SELECT * FROM trnSTDTable WHERE MatrixId = ?", (matrix_id,)
        ).fetchall()

    def upsert_std_entry(self, conn: sqlite3.Connection,
                          matrix_id: int, type_: str,
                          element_id: int, curve_id: int,
                          lower_sample_id: int = 0,
                          upper_sample_id: int = 0) -> int:
        conn.execute(
            """INSERT OR IGNORE INTO trnSTDTable
               (MatrixId, Type, ElementId, CurveID, LowerSampleID, UpperSampleID)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (matrix_id, type_, element_id, curve_id,
             lower_sample_id, upper_sample_id)
        )
        row = conn.execute(
            "SELECT StdID FROM trnSTDTable WHERE MatrixId=? AND ElementId=? AND CurveID=?",
            (matrix_id, element_id, curve_id)
        ).fetchone()
        return row["StdID"]

    # ------------------------------------------------------------------ #
    #  trnBurnResult                                                       #
    #  Columns: RID, ElementId, Conc                                      #
    # ------------------------------------------------------------------ #

    def insert_burn_result(self, conn: sqlite3.Connection,
                            rid: int, element_id: int, conc: float):
        conn.execute(
            "INSERT INTO trnBurnResult (RID, ElementId, Conc) VALUES (?, ?, ?)",
            (rid, element_id, conc)
        )

    def get_burn_results(self, conn: sqlite3.Connection, rid: int) -> list:
        return conn.execute(
            "SELECT * FROM trnBurnResult WHERE RID = ?", (rid,)
        ).fetchall()

    # ------------------------------------------------------------------ #
    #  trnCheckSample                                                      #
    # ------------------------------------------------------------------ #

    def get_check_samples(self, conn: sqlite3.Connection, matrix_id: int) -> list:
        return conn.execute(
            "SELECT * FROM trnCheckSample WHERE MatrixId = ?", (matrix_id,)
        ).fetchall()

    def upsert_check_sample(self, conn: sqlite3.Connection,
                             matrix_id: int, name: str,
                             is_absolute: bool = False,
                             is_control: bool = False,
                             type_: str = "Check") -> int:
        conn.execute(
            """INSERT OR IGNORE INTO trnCheckSample
               (MatrixId, SampleName, Absolute, ControlSample, Type)
               VALUES (?, ?, ?, ?, ?)""",
            (matrix_id, name, str(is_absolute), str(is_control), type_)
        )
        row = conn.execute(
            "SELECT CSID FROM trnCheckSample WHERE MatrixId = ? AND SampleName = ?",
            (matrix_id, name)
        ).fetchone()
        return row["CSID"]

    # ------------------------------------------------------------------ #
    #  trnSUS                                                              #
    #  Columns: SUSID, ElementId, Conc, CurveID                          #
    # ------------------------------------------------------------------ #

    def get_sus_results(self, conn: sqlite3.Connection, sus_sample_id: int) -> list:
        return conn.execute(
            "SELECT * FROM trnSUS WHERE SUSID = ?", (sus_sample_id,)
        ).fetchall()

    def upsert_sus_result(self, conn: sqlite3.Connection,
                           sus_sample_id: int, element_id: int,
                           conc: float, curve_id: int):
        conn.execute(
            """INSERT OR REPLACE INTO trnSUS (SUSID, ElementId, Conc, CurveID)
               VALUES (?, ?, ?, ?)""",
            (sus_sample_id, element_id, conc, curve_id)
        )

    # ------------------------------------------------------------------ #
    #  Utility                                                             #
    # ------------------------------------------------------------------ #

    def table_exists(self, conn: sqlite3.Connection, table_name: str) -> bool:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,)
        ).fetchone()
        return row is not None

    def row_count(self, conn: sqlite3.Connection, table_name: str) -> int:
        row = conn.execute(f"SELECT COUNT(*) FROM [{table_name}]").fetchone()
        return row[0]
