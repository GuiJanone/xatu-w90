#!/usr/bin/env python3

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np


@dataclass
class QBlock:
    source: Path
    q_index: int
    q: np.ndarray
    matrix: np.ndarray


@dataclass
class ChebEpsilonFile:
    path: Path
    object_name: str
    screening_mode: str
    representation: str
    stored_matrix: str
    nGs: int
    Nz: int
    matrix_rows: int
    matrix_cols: int
    zmin: float
    zmax: float
    x_nodes: np.ndarray
    z_nodes: np.ndarray
    weights: np.ndarray
    g_vectors: np.ndarray
    blocks: list[QBlock]


def parse_numeric_list_after_key(text, key):
    parts = text.split()
    if not parts or parts[0] != key:
        raise ValueError(f"Expected numeric list headed by {key}: {text}")
    values = parts[1:]
    if values and values[0] == "=":
        values = values[1:]
    try:
        return [float(value) for value in values]
    except ValueError as error:
        raise ValueError(f"Malformed numeric list for {key}: {text}") from error


def parse_header_line(line, metadata):
    text = line[1:].strip()
    if not text:
        return None

    if text.startswith("G_index"):
        parts = text.split()
        if len(parts) > 1 and parts[1] == "=":
            parts.pop(1)
        if len(parts) < 5:
            raise ValueError(f"Malformed G_index header line: {line.rstrip()}")
        metadata.setdefault("g_vectors", {})[int(parts[1])] = [
            float(parts[2]),
            float(parts[3]),
            float(parts[4]),
        ]
        return None

    if text.startswith("q_index"):
        parts = text.split()
        if len(parts) > 1 and parts[1] == "=":
            parts.pop(1)
        if len(parts) < 2:
            raise ValueError(f"Malformed q_index header line: {line.rstrip()}")
        return ("q_index", int(parts[1]))

    if text.startswith("q"):
        parts = text.split()
        if parts[0] != "q":
            return None
        if len(parts) > 1 and parts[1] == "=":
            parts.pop(1)
        if len(parts) < 4:
            raise ValueError(f"Malformed q header line: {line.rstrip()}")
        return ("q", np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=float))

    for key in ("x_nodes", "z_nodes_A", "weights"):
        if text.startswith(key):
            metadata[key] = np.array(parse_numeric_list_after_key(text, key), dtype=float)
            return None

    if "=" in text:
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key in {"nGs", "Nz", "matrix_rows", "matrix_cols", "n_qpoints"}:
            metadata[key] = int(value.split()[0])
        elif key in {"zmin", "zmax"}:
            metadata[key] = float(value.split()[0])
        elif key == "screening.mode":
            metadata["screening_mode"] = value
        elif key == "object":
            metadata["object_name"] = value
        elif key == "representation":
            metadata["representation"] = value
        elif key == "stored_matrix":
            metadata["stored_matrix"] = value
    return None


def metadata_value(metadata, key, path):
    if key not in metadata:
        raise ValueError(f"{path}: missing required header metadata: {key}")
    return metadata[key]


def read_matrix_rows(input_file, path, q_index, matrix_rows, matrix_cols, start_line_number):
    rows = []
    line_number = start_line_number
    while len(rows) < matrix_rows:
        line = input_file.readline()
        if line == "":
            raise ValueError(
                f"{path}: q_index {q_index} has {len(rows)} rows but expected {matrix_rows}"
            )
        line_number += 1
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            raise ValueError(
                f"{path}: q_index {q_index} ended before {matrix_rows} numeric rows"
            )

        values = np.fromstring(stripped, sep=" ")
        expected_values = 2 * matrix_cols
        if values.size != expected_values:
            raise ValueError(
                f"{path}: q_index {q_index} row {len(rows) + 1} at line {line_number} "
                f"has {values.size} values but expected {expected_values}"
            )
        rows.append(values[0::2] + 1j * values[1::2])
    return np.vstack(rows), line_number


def read_cheb_epsilon_file(path):
    path = Path(path)
    metadata = {}
    blocks = []
    line_number = 0

    with path.open("r", encoding="utf-8") as input_file:
        while True:
            line = input_file.readline()
            if line == "":
                break
            line_number += 1
            stripped = line.strip()
            if not stripped:
                continue
            if not stripped.startswith("#"):
                raise ValueError(f"{path}: numeric matrix row found before q_index")

            parsed = parse_header_line(stripped, metadata)
            if parsed is None:
                continue
            if parsed[0] != "q_index":
                raise ValueError(f"{path}: q vector found before q_index at line {line_number}")

            q_index = parsed[1]
            q = None
            while q is None:
                q_line = input_file.readline()
                if q_line == "":
                    raise ValueError(f"{path}: q_index {q_index} is missing q header")
                line_number += 1
                q_stripped = q_line.strip()
                if not q_stripped:
                    continue
                if not q_stripped.startswith("#"):
                    raise ValueError(f"{path}: q_index {q_index} is missing q header")
                q_parsed = parse_header_line(q_stripped, metadata)
                if q_parsed is None:
                    continue
                if q_parsed[0] != "q":
                    raise ValueError(f"{path}: expected q header after q_index {q_index}")
                q = q_parsed[1]

            n_gs = metadata_value(metadata, "nGs", path)
            nz = metadata_value(metadata, "Nz", path)
            matrix_rows = metadata_value(metadata, "matrix_rows", path)
            matrix_cols = metadata.get("matrix_cols", matrix_rows)
            expected_dim = n_gs * nz
            if matrix_rows != expected_dim or matrix_cols != expected_dim:
                raise ValueError(
                    f"{path}: matrix shape ({matrix_rows}, {matrix_cols}) does not match "
                    f"nGs*Nz={expected_dim}"
                )

            matrix, line_number = read_matrix_rows(
                input_file, path, q_index, matrix_rows, matrix_cols, line_number
            )
            if matrix.shape[0] != matrix.shape[1]:
                raise ValueError(f"{path}: q_index {q_index} matrix is not square")
            blocks.append(QBlock(source=path, q_index=q_index, q=q, matrix=matrix))

    n_gs = metadata_value(metadata, "nGs", path)
    nz = metadata_value(metadata, "Nz", path)
    matrix_rows = metadata_value(metadata, "matrix_rows", path)
    matrix_cols = metadata.get("matrix_cols", matrix_rows)
    z_nodes = metadata_value(metadata, "z_nodes_A", path)
    x_nodes = metadata.get("x_nodes", np.empty(0, dtype=float))
    weights = metadata.get("weights", np.empty(0, dtype=float))
    zmin = metadata.get("zmin", float(np.min(z_nodes)))
    zmax = metadata.get("zmax", float(np.max(z_nodes)))

    if len(z_nodes) != nz:
        raise ValueError(f"{path}: z_nodes_A has {len(z_nodes)} entries but Nz={nz}")
    if x_nodes.size not in {0, nz}:
        raise ValueError(f"{path}: x_nodes has {x_nodes.size} entries but Nz={nz}")
    if weights.size not in {0, nz}:
        raise ValueError(f"{path}: weights has {weights.size} entries but Nz={nz}")
    if not blocks:
        raise ValueError(f"{path}: no q blocks found")

    g_metadata = metadata.get("g_vectors", {})
    if len(g_metadata) == n_gs:
        g_vectors = np.array([g_metadata[index] for index in range(n_gs)], dtype=float)
    else:
        g_vectors = np.empty((0, 3), dtype=float)

    op = ChebEpsilonFile(
        path=path,
        object_name=metadata.get("object_name", "unknown"),
        screening_mode=metadata.get("screening_mode", ""),
        representation=metadata.get("representation", ""),
        stored_matrix=metadata.get("stored_matrix", ""),
        nGs=n_gs,
        Nz=nz,
        matrix_rows=matrix_rows,
        matrix_cols=matrix_cols,
        zmin=zmin,
        zmax=zmax,
        x_nodes=x_nodes,
        z_nodes=z_nodes,
        weights=weights,
        g_vectors=g_vectors,
        blocks=blocks,
    )
    validate_cheb_file(op)
    return op


def validate_cheb_file(op):
    if op.screening_mode != "q2d_chebyshev":
        raise ValueError(f"{op.path}: expected screening.mode = q2d_chebyshev")
    if op.object_name != "epsilon_operator":
        raise ValueError(
            f"{op.path}: expected object = epsilon_operator, got {op.object_name!r}. "
            "Average epsilon first, not inverse epsilon."
        )
    if op.matrix_rows != op.matrix_cols:
        raise ValueError(f"{op.path}: matrix shape must be square")
    if op.matrix_rows % op.Nz != 0:
        raise ValueError(f"{op.path}: matrix dimension is not divisible by Nz")
    if op.matrix_rows != op.nGs * op.Nz:
        raise ValueError(f"{op.path}: matrix dimension does not match nGs*Nz")
    if op.representation != "G,z_collocation_quadrature_weighted_operator":
        raise ValueError(
            f"{op.path}: unsupported representation {op.representation!r}; expected "
            "G,z_collocation_quadrature_weighted_operator"
        )


def reconstruct_cheb_weights(nz, zmin, zmax):
    x_nodes = np.array([np.cos(np.pi * (j + 0.5) / nz) for j in range(nz)], dtype=float)
    c_matrix = np.empty((nz, nz), dtype=float)
    for j, x in enumerate(x_nodes):
        theta = np.arccos(x)
        for n in range(nz):
            c_matrix[j, n] = np.cos(n * theta)

    zscale = 0.5 * (zmax - zmin)
    moments = np.zeros(nz, dtype=float)
    for n in range(nz):
        if n == 0:
            moments[n] = 2.0 * zscale
        elif n % 2 == 0:
            moments[n] = 2.0 * zscale / (1.0 - n * n)
    return np.linalg.solve(c_matrix.T, moments)


def parse_g_indices(value, n_gs):
    if value is None:
        return list(range(n_gs))

    selected = []
    for item in value.split(","):
        part = item.strip()
        if not part:
            continue
        if ":" in part:
            pieces = part.split(":")
            if len(pieces) not in {2, 3}:
                raise ValueError(f"Invalid --g-indices range: {part}")
            start = int(pieces[0]) if pieces[0] else 0
            stop = int(pieces[1]) if pieces[1] else n_gs
            step = int(pieces[2]) if len(pieces) == 3 and pieces[2] else 1
            selected.extend(range(start, stop, step))
        elif "-" in part and not part.startswith("-"):
            start_text, stop_text = part.split("-", 1)
            selected.extend(range(int(start_text), int(stop_text) + 1))
        else:
            selected.append(int(part))

    if not selected:
        raise ValueError("--g-indices selected no G vectors")
    unique = []
    seen = set()
    for index in selected:
        if index < 0 or index >= n_gs:
            raise ValueError(f"G index {index} is out of bounds for nGs={n_gs}")
        if index not in seen:
            seen.add(index)
            unique.append(index)
    return unique


def average_epsilon(block, nz, weights, d_perp, g_indices):
    # XATU writes the collocation operator, not the raw sampled kernel.
    # From ExcitonTB::compute_chebyshev_DielectricMatrix:
    #   K_grid = sampled K(z_i,z_j)
    #   K_op[:, J=(G',j)] = K_grid[:, J] * w_j
    #   M = epsilon_operator = I - K_op
    # Therefore, with the collocation delta represented as delta_ij / w_j,
    #   M_{G i, G' j} = w_j * epsilon_{G G'}(q; z_i, z_j).
    # Pedro's diagnostic is
    #   epsbar_GG' = (1/d_perp) sum_ij w_i w_j epsilon_GG'(q; z_i,z_j)
    # so for the stored XATU operator this becomes
    #   epsbar_GG' = (1/d_perp) sum_ij w_i M_{G i, G' j}.
    # This is intentionally not an average of epsilon^{-1}(q,z,z').
    matrix = block.matrix
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{block.source}: q_index {block.q_index} matrix is not square")
    if matrix.shape[0] % nz != 0:
        raise ValueError(f"{block.source}: q_index {block.q_index} dimension is not divisible by Nz")

    n_selected = len(g_indices)
    epsbar = np.empty((n_selected, n_selected), dtype=complex)
    left_weights = weights[:, None]
    for out_i, i_g in enumerate(g_indices):
        row_start = i_g * nz
        row_stop = row_start + nz
        for out_j, j_g in enumerate(g_indices):
            col_start = j_g * nz
            col_stop = col_start + nz
            z_block = matrix[row_start:row_stop, col_start:col_stop]
            epsbar[out_i, out_j] = np.sum(left_weights * z_block) / d_perp
    return epsbar


def composite_index(i_g, iz, n_gs, nz, layout):
    if layout == "g-major":
        return i_g * nz + iz
    if layout == "z-major":
        return iz * n_gs + i_g
    raise ValueError(f"unknown layout: {layout}")


def average_epsilon_diagnostic(block, op, weights, d_perp, layout, weighting):
    n_gs = op.nGs
    nz = op.Nz
    matrix = block.matrix
    epsbar = np.empty((n_gs, n_gs), dtype=complex)

    for i_g in range(n_gs):
        for j_g in range(n_gs):
            total = 0.0j
            for iz in range(nz):
                left_weight = weights[iz]
                row = composite_index(i_g, iz, n_gs, nz, layout)
                for jz in range(nz):
                    col = composite_index(j_g, jz, n_gs, nz, layout)
                    value = matrix[row, col]
                    if weighting == "right":
                        total += left_weight * value
                    elif weighting == "sqrt":
                        total += np.sqrt(left_weight) * value * np.sqrt(weights[jz])
                    else:
                        raise ValueError(f"unknown weighting: {weighting}")
            epsbar[i_g, j_g] = total / d_perp
    return epsbar


def relative_hermiticity_error(matrix):
    numerator = np.linalg.norm(matrix - matrix.conj().T)
    denominator = np.linalg.norm(matrix)
    if denominator == 0.0:
        return float(numerator)
    return float(numerator / denominator)


def format_complex(value):
    return f"{value.real:.16e}{value.imag:+.16e}j"


def print_g0_diagnostic(op):
    if op.g_vectors.size == 0:
        print("G_index 0: unavailable in header")
        return
    g0 = op.g_vectors[0]
    is_zero = bool(np.allclose(g0, np.zeros(3), rtol=0.0, atol=1e-12))
    print(
        "G_index 0: "
        f"({g0[0]:.16g}, {g0[1]:.16g}, {g0[2]:.16g}); "
        f"is_zero={is_zero}"
    )


def command_diagnose(op, weights, d_perp, max_q):
    print(f"input: {op.path}")
    print(f"index_map header: iG * Nz + iz")
    print(f"nGs: {op.nGs}")
    print(f"Nz: {op.Nz}")
    print(f"d_perp: {d_perp:.16g}")
    print(f"weights_sum: {float(np.sum(weights)):.16g}")
    print_g0_diagnostic(op)

    cases = [
        ("a_g_major_right", "g-major", "right"),
        ("b_z_major_right", "z-major", "right"),
        ("c_g_major_sqrt", "g-major", "sqrt"),
        ("d_z_major_sqrt", "z-major", "sqrt"),
    ]

    for block in op.blocks[:max_q]:
        print(f"\nq_index {block.q_index}: |q|={q_abs(block.q):.16e}")
        for label, layout, weighting in cases:
            try:
                epsbar = average_epsilon_diagnostic(block, op, weights, d_perp, layout, weighting)
                inv = np.linalg.inv(epsbar)
                epsilon_m = 1.0 / inv[0, 0]
                herm = relative_hermiticity_error(epsbar)
                print(
                    f"{label}: herm={herm:.16e}; "
                    f"epsbar00={format_complex(epsbar[0, 0])}; "
                    f"inv00={format_complex(inv[0, 0])}; "
                    f"epsilon_M={format_complex(epsilon_m)}"
                )
            except np.linalg.LinAlgError as error:
                print(f"{label}: inversion_failed={error}")


def q_abs(q):
    return float(np.linalg.norm(q))


def warn(message):
    print(f"Warning: {message}", file=sys.stderr)


def compute_inverse_blocks(blocks, reference, weights, d_perp, g_indices, verbose):
    results = []
    for block in blocks:
        if q_abs(block.q) < 1e-10:
            warn(
                f"{block.source}: q_index {block.q_index} is q=0; treatment depends on "
                "XATU's dielectric regularization."
            )
        epsbar = average_epsilon(block, reference.Nz, weights, d_perp, g_indices)
        if not np.all(np.isfinite(epsbar)):
            raise ValueError(f"{block.source}: q_index {block.q_index} has non-finite averaged epsilon values")
        condition_number = float(np.linalg.cond(epsbar))
        if verbose:
            print(f"q_index {block.q_index}: q_abs={q_abs(block.q):.16g}, cond(epsbar)={condition_number:.16e}")
        try:
            epsbar_inv = np.linalg.inv(epsbar)
        except np.linalg.LinAlgError:
            print(
                f"Failed to invert epsbar for {block.source}, q_index {block.q_index}, "
                f"q={block.q.tolist()}, condition_number={condition_number:.16e}",
                file=sys.stderr,
            )
            raise
        if not np.all(np.isfinite(epsbar_inv)):
            raise ValueError(f"{block.source}: q_index {block.q_index} has non-finite inverse values")

        epsilon_m = 1.0 / epsbar_inv[0, 0]
        if abs(epsilon_m.imag) > max(1e-8, 0.1 * abs(epsilon_m.real)):
            warn(
                f"{block.source}: q_index {block.q_index} has large Im epsilon_M "
                f"({epsilon_m.imag:.6g}) compared with Re epsilon_M ({epsilon_m.real:.6g})"
            )
        results.append(
            {
                "source": str(block.source),
                "q_index": block.q_index,
                "q": block.q,
                "condition_number": condition_number,
                "epsbar_inv": epsbar_inv,
                "epsilon_m": epsilon_m,
            }
        )
    return results


def write_regular_2d_inverse(path, results):
    path = Path(path)
    with path.open("w", encoding="utf-8") as output_file:
        for result in results:
            matrix = result["epsbar_inv"]
            for row in range(matrix.shape[0]):
                values = []
                for col in range(matrix.shape[1]):
                    value = matrix[row, col]
                    values.append(f"{value.real:11.7f}{value.imag:11.7f}")
                output_file.write("".join(values) + "\n")


def write_macro_csv(path, results):
    path = Path(str(path) + "_macro.csv")
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "qx",
                "qy",
                "q_abs",
                "epsbar_inv_00_real",
                "epsbar_inv_00_imag",
                "epsilon_M_real",
                "epsilon_M_imag",
            ]
        )
        for result in results:
            q = result["q"]
            inv00 = result["epsbar_inv"][0, 0]
            epsilon_m = result["epsilon_m"]
            writer.writerow(
                [
                    f"{q[0]:.17g}",
                    f"{q[1]:.17g}",
                    f"{q_abs(q):.17g}",
                    f"{inv00.real:.17g}",
                    f"{inv00.imag:.17g}",
                    f"{epsilon_m.real:.17g}",
                    f"{epsilon_m.imag:.17g}",
                ]
            )
    return path


def write_metadata(path, op, weights, d_perp, g_indices, results, weights_source):
    path = Path(str(path) + ".meta.json")
    payload = {
        "source_epsilon_files": [str(op.path)],
        "d_perp": d_perp,
        "zmin": op.zmin,
        "zmax": op.zmax,
        "Nz": op.Nz,
        "nG": len(g_indices),
        "source_nG": op.nGs,
        "g_indices": g_indices,
        "q_list": [
            {
                "source": result["source"],
                "q_index": result["q_index"],
                "qx": float(result["q"][0]),
                "qy": float(result["q"][1]),
                "qz": float(result["q"][2]),
                "q_abs": q_abs(result["q"]),
                "condition_number": result["condition_number"],
            }
            for result in results
        ],
        "weights_source": weights_source,
        "weights_sum": float(np.sum(weights)),
        "script_name": Path(__file__).name,
        "date_time_utc": datetime.now(timezone.utc).isoformat(),
        "formula": (
            "XATU stores M_Gi,Gpj = w_j * epsilon_GG'(q; z_i,z_j), so "
            "epsbar_GG'(q) = sum_ij w_i M_Gi,Gpj / d_perp; output is inverse(epsbar)."
        ),
    }
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.write("\n")
    return path


def positive_float(value):
    number = float(value)
    if number <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def default_output_path(input_path):
    input_path = Path(input_path)
    name = input_path.name
    suffix = "_q2d_cheb_epsilon.dat"
    if name.endswith(suffix):
        output_name = name[: -len(suffix)] + "_q2d_cheb_avg_invepsilon.dat"
    else:
        output_name = input_path.stem + "_avg_invepsilon.dat"
    return input_path.with_name(output_name)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Average XATU q2d_chebyshev epsilon_operator over z,z' with Pedro's "
            "Q2D prescription, invert the reduced G,G' matrix, and write the "
            "regular 2D inverse-dielectric file format."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to one Chebyshev epsilon file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output regular 2D inverse dielectric file. Defaults beside --input.",
    )
    parser.add_argument(
        "--d-perp",
        type=positive_float,
        default=None,
        help="Physical averaging thickness in Angstrom. Defaults to zmax - zmin.",
    )
    parser.add_argument(
        "--g-indices",
        default=None,
        help="G indices to include, e.g. '0,2,4', '0-4', or Python-like '0:5:2'. Defaults to all.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Print indexing/weighting diagnostics for this file and do not write output.",
    )
    parser.add_argument(
        "--diagnose-max-q",
        type=int,
        default=5,
        help="Maximum number of q blocks to print in --diagnose mode.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print parsed dimensions and diagnostics.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    warn(
        "This averages the stored Chebyshev collocation operator as a diagnostic. "
        "It does not reproduce the symmetrized averaged Q2D dielectric matrix used "
        "in Pedro's Q2D epsilon_M(q) curves."
    )
    op = read_cheb_epsilon_file(args.input)
    output = args.output if args.output is not None else default_output_path(op.path)

    if op.weights.size == op.Nz:
        weights = op.weights
        weights_source = "read_from_xatu_header"
    else:
        weights = reconstruct_cheb_weights(op.Nz, op.zmin, op.zmax)
        weights_source = "reconstructed_from_xatu_cheb_grid"
        warn("Chebyshev weights were absent; reconstructed XATU's ChebGrid quadrature weights.")

    d_perp = args.d_perp if args.d_perp is not None else float(op.zmax - op.zmin)
    print(f"Using d_perp = {d_perp:.16g} Angstrom")

    if len(weights) != op.Nz:
        raise ValueError(f"weights length {len(weights)} does not match Nz={op.Nz}")
    weights_sum = float(np.sum(weights))
    if not np.isclose(weights_sum, d_perp, rtol=1e-8, atol=1e-10):
        warn(f"sum(weights) = {weights_sum:.16g}, which differs from d_perp = {d_perp:.16g}")

    if args.diagnose:
        command_diagnose(op, weights, d_perp, args.diagnose_max_q)
        return 0

    g_indices = parse_g_indices(args.g_indices, op.nGs)

    if args.verbose:
        print(f"input: {op.path}")
        print(f"q blocks: {len(op.blocks)}")
        print(f"source nGs: {op.nGs}")
        print(f"output nG: {len(g_indices)}")
        print(f"Nz: {op.Nz}")
        print(f"z range: {op.zmin:.16g} {op.zmax:.16g}")
        print(f"weights source: {weights_source}")
        print(f"weights sum: {weights_sum:.16g}")
        print(f"output: {output}")

    results = compute_inverse_blocks(op.blocks, op, weights, d_perp, g_indices, args.verbose)
    write_regular_2d_inverse(output, results)
    meta_path = write_metadata(output, op, weights, d_perp, g_indices, results, weights_source)
    csv_path = write_macro_csv(output, results)

    print(f"Wrote {output}")
    print(f"Wrote {meta_path}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
