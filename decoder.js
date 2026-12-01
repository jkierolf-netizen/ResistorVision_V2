
"use strict";

const DIGITS = {
    black: 0,
    brown: 1,
    red: 2,
    orange: 3,
    yellow: 4,
    green: 5,
    blue: 6,
    violet: 7,
    gray: 8,
    white: 9
};

const MULTIPLIERS = Object.fromEntries(
    Object.entries(DIGITS).map(
        ([color, digit]) => [color, 10 ** digit]
    )
);

MULTIPLIERS.gold = 0.1;
MULTIPLIERS.silver = 0.01;

const TOLERANCES = {
    brown: 1,
    red: 2,
    green: 0.5,
    blue: 0.25,
    violet: 0.1,
    gray: 0.05,
    gold: 5,
    silver: 10
};

const BAND_COLORS = {
    black: "#171717",
    brown: "#754125",
    red: "#dc2626",
    orange: "#f97316",
    yellow: "#eab308",
    green: "#16a34a",
    blue: "#2563eb",
    violet: "#9333ea",
    gray: "#808080",
    white: "#ffffff",
    gold: "#c9a33e",
    silver: "#b9bec7"
};

function formatResistance(value) {

    const clean = n => Number(n.toPrecision(10));

    if (value >= 1e9)
        return `${clean(value / 1e9)} GΩ`;

    if (value >= 1e6)
        return `${clean(value / 1e6)} MΩ`;

    if (value >= 1e3)
        return `${clean(value / 1e3)} kΩ`;

    return `${clean(value)} Ω`;
}

function decodeColors(colors) {

    colors = colors.map(c => c.toLowerCase());

    const count = colors.length;

    if (![3, 4, 5].includes(count))
        return null;

    const digitCount = count === 5 ? 3 : 2;

    const digits = colors.slice(0, digitCount);

    if (digits.some(c => !(c in DIGITS)))
        return null;

    if (digits[0] === "black")
        return null;

    const multiplier = colors[digitCount];

    if (!(multiplier in MULTIPLIERS))
        return null;

    let tolerance = 20;

    if (count !== 3) {

        const lastColor = colors[count - 1];

        if (!(lastColor in TOLERANCES))
            return null;

        tolerance = TOLERANCES[lastColor];
    }

    let number = 0;

    for (const color of digits) {

        number = number * 10 + DIGITS[color];
    }

    const resistance = number * MULTIPLIERS[multiplier];

    return {
        resistance_ohms: resistance,
        tolerance_percent: tolerance,
        formatted: formatResistance(resistance),
        colors: colors,
        band_count: count
    };
}

function decoderFailure(status, bandCount = 0) {

    return {
        status: status,
        band_count: bandCount,
        resistance_ohms: null,
        tolerance_percent: null
    };
}

function insideResistor(center, box, margin = 0.05) {

    const [x, y] = center;
    const [x1, y1, x2, y2] = box;

    const marginX = margin * (x2 - x1);
    const marginY = margin * (y2 - y1);

    return (
        x >= x1 - marginX &&
        x <= x2 + marginX &&
        y >= y1 - marginY &&
        y <= y2 + marginY
    );
}

function lineBoxInterval([x, y], [ux, uy], [left, top, right, bottom]) {
    const intervals = [[left, right, x, ux], [top, bottom, y, uy]]
        .filter(([, , , axis]) => Math.abs(axis) > 1e-6)
        .map(([low, high, center, axis]) => [(low - center) / axis, (high - center) / axis].sort((a, b) => a - b));
    return [Math.max(...intervals.map(interval => interval[0])),
        Math.min(...intervals.map(interval => interval[1]))];
}

function decodeDetections(
    detections,
    settings = {}
) {

    const allowedCounts =
        settings.automatic_recognition_bands ?? [4, 5];

    const gapRatio =
        settings.gap_ratio ?? 1.10;

    const alignmentLimit =
        settings.alignment_ratio_limit ?? 0.35;

    const margin =
        settings.resistor_box_margin ?? 0.05;

    const resistors = detections.filter(
        d => d.class === "resistor"
    );

    if (resistors.length === 0)
        return decoderFailure("no_resistor");

    if (resistors.length > 1)
        return decoderFailure("multiple_resistors");

    const resistor = resistors[0];

    const bands = detections.filter(
        d => d.class !== "resistor" &&
             insideResistor(d.center, resistor.box, margin)
    );

    const count = bands.length;

    if (!allowedCounts.includes(count))
        return decoderFailure(
            "unsupported_band_count", count
        );

    const meanX = bands.reduce(
        (sum, band) => sum + band.center[0], 0
    ) / count;

    const meanY = bands.reduce(
        (sum, band) => sum + band.center[1], 0
    ) / count;

    const centered = bands.map(band => [
        band.center[0] - meanX,
        band.center[1] - meanY
    ]);

    // PCA using a two-dimensional covariance matrix.

    let xx = 0;
    let yy = 0;
    let xy = 0;

    for (const [x, y] of centered) {

        xx += x * x;
        yy += y * y;
        xy += x * y;
    }

    const trace = xx + yy;

    const delta = Math.hypot(xx - yy, 2 * xy);

    const lambda1 = (trace + delta) / 2;

    const lambda2 = Math.max(
        0, (trace - delta) / 2
    );

    if (Math.sqrt(lambda1) < 1e-6)
        return decoderFailure(
            "invalid_orientation", count
        );

    const alignment = Math.sqrt(lambda2 / lambda1);

    if (alignment > alignmentLimit)
        return decoderFailure(
            "unclear_band_alignment", count
        );

    const theta = 0.5 * Math.atan2(
        2 * xy, xx - yy
    );

    let axisX = Math.cos(theta);
    let axisY = Math.sin(theta);

    // Match the deterministic axis convention in Python.

    if (Math.abs(axisX) >= Math.abs(axisY)) {

        if (axisX < 0) {
            axisX = -axisX;
            axisY = -axisY;
        }

    } else {

        if (axisY < 0) {
            axisX = -axisX;
            axisY = -axisY;
        }
    }

    const ordered = bands.map((band, i) => ({

        ...band,

        position:
            centered[i][0] * axisX +
            centered[i][1] * axisY

    })).sort((a, b) => a.position - b.position);

    const colors = ordered.map(band => band.class);

    const gaps = [];

    for (let i = 1; i < ordered.length; i++) {

        gaps.push(
            ordered[i].position -
            ordered[i - 1].position
        );
    }

    if (gaps.some(gap => gap <= 1e-6))
        return decoderFailure(
            "overlapping_band_centers", count
        );

    const forward = decodeColors(colors);

    const reverse = decodeColors(
        [...colors].reverse()
    );

    let selected;
    let direction;

    const close = (a, b) =>
        Math.abs(a - b) <= 1e-8 + 1e-5 * Math.abs(b);

    if (forward && !reverse) {

        selected = forward;
        direction = "forward";

    } else if (reverse && !forward) {

        selected = reverse;
        direction = "reversed";

    } else if (!forward && !reverse) {

        return decoderFailure(
            "invalid_color_sequence", count
        );

    } else {

        const sameValue = close(
            forward.resistance_ohms,
            reverse.resistance_ohms
        );

        const sameTolerance = close(
            forward.tolerance_percent,
            reverse.tolerance_percent
        );

        const firstGap = gaps[0];

        const lastGap = gaps[gaps.length - 1];

        let endHint = null;
        if (count === 3 && settings.three_band_edge_hint) {
            const [start, end] = lineBoxInterval([meanX, meanY], [axisX, axisY], resistor.box);
            const leading = ordered[0].position - start;
            const trailing = end - ordered.at(-1).position;
            // The first stripe is generally nearer a body end. Use only clear asymmetry.
            if (leading >= 0 && trailing >= 0 &&
                Math.abs(leading - trailing) >= 0.12 * (end - start) &&
                Math.max(leading, trailing) >= 1.6 * Math.min(leading, trailing)) {
                endHint = leading < trailing ? "forward" : "reversed";
            }
        }

        if (sameValue && sameTolerance) {

            selected = forward;
            direction = "equivalent";

        } else if (
            endHint === "forward" || (count >= 4 && lastGap > firstGap * gapRatio)
        ) {

            selected = forward;
            direction = "forward";

        } else if (
            endHint === "reversed" || (count >= 4 && firstGap > lastGap * gapRatio)
        ) {

            selected = reverse;
            direction = "reversed";

        } else {

            return decoderFailure(
                "ambiguous_direction", count
            );
        }
    }

    const meanConfidence = bands.reduce(
        (sum, band) => sum + band.confidence, 0
    ) / count;

    return {
        ...selected,
        status: "success",
        direction: direction,
        angle_degrees:
            Math.atan2(axisY, axisX) * 180 / Math.PI,
        mean_band_confidence: meanConfidence
    };
}
