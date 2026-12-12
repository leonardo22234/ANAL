/* DataLens-style dashboard application logic */
(function () {
  "use strict";

  var S = DATA.sessions;
  var M = DATA.meta || DATA;
  var GROUPS = ["A", "B"];
  var GROUP_COLORS = ["#335cff", "#ff7a45"];
  var AGE_ORDER = ["18-25", "26-35", "36-45", "45+", "<18", "Не указан"];
  var DEVICE_ORDER = ["Android", "iOS", "Не указан"];
  var Z = 1.959963984540054;
  var DOW = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"];
  var toastTimer = null;
  var plotConfig = { responsive: true, displayModeBar: false, displaylogo: false };
  var state = {
    tab: "ab",
    dateFrom: M.dates[0],
    dateTo: M.dates[M.dates.length - 1],
    city: "all",
    device: "all",
    age: "all",
    group: "all",
    dim: "city",
    metric: "conv",
    range: 90
  };
  var dateIndex = {};
  M.dates.forEach(function (d, i) { dateIndex[d] = i; });

  var cache = {};

  /* ---------- formatting ---------- */
  var nf0 = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 0 });
  var nf1 = new Intl.NumberFormat("ru-RU", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  var nf2 = new Intl.NumberFormat("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  var nf3 = new Intl.NumberFormat("ru-RU", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

  function n0(x) { return isFinite(x) ? nf0.format(x) : "—"; }
  function n1(x) { return isFinite(x) ? nf1.format(x) : "—"; }
  function n2(x) { return isFinite(x) ? nf2.format(x) : "—"; }
  function pct(x, d) {
    if (!isFinite(x)) return "—";
    return (d === 2 ? nf2.format(x * 100) : nf1.format(x * 100)) + "\u00A0%";
  }
  function pp(x) {
    if (!isFinite(x)) return "—";
    return (x > 0 ? "+" : x < 0 ? "\u2212" : "") + nf2.format(Math.abs(x) * 100) + "\u00A0п.п.";
  }
  function fmtP(p) {
    if (!isFinite(p)) return "—";
    if (p < 0.001) return "<\u00A00,001";
    return nf3.format(p);
  }
  function pBadge(p) {
    if (!isFinite(p)) return '<span class="badge ns">нет данных</span>';
    return p < 0.05
      ? '<span class="badge sig">значимо</span>'
      : '<span class="badge ns">не значимо</span>';
  }
  function signed(x, digits) {
    if (!isFinite(x)) return "—";
    var f = digits === 2 ? nf2 : nf1;
    return (x > 0 ? "+" : x < 0 ? "\u2212" : "") + f.format(Math.abs(x));
  }
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function dateRu(iso) {
    if (!iso || iso.length < 10) return iso || "—";
    return iso.slice(8, 10) + "." + iso.slice(5, 7) + "." + iso.slice(0, 4);
  }
  function dateShort(iso) {
    if (!iso || iso.length < 10) return iso || "";
    return iso.slice(8, 10) + "." + iso.slice(5, 7);
  }
  function setPrintMeta(text) {
    var el = document.getElementById("printMeta");
    if (el) el.textContent = text;
  }
  function showToast(msg) {    var el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { el.classList.remove("show"); }, 2600);
  }
  function csvCell(value) {
    var s = value == null ? "" : String(value);
    return /[;"\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  function downloadCsv(filename, rows) {
    var text = "\ufeff" + rows.map(function (r) { return r.map(csvCell).join(";"); }).join("\r\n");
    var blob = new Blob([text], { type: "text/csv;charset=utf-8;" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1500);
  }

  /* ---------- statistics ---------- */
  function erf(x) {
    var sign = x < 0 ? -1 : 1;
    x = Math.abs(x);
    var a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741,
      a4 = -1.453152027, a5 = 1.061405429, pp = 0.3275911;
    var t = 1 / (1 + pp * x);
    var y = 1 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
    return sign * y;
  }
  function normSf(z) { return 0.5 * (1 - erf(z / Math.SQRT2)); }
  function twoSided(z) { return 2 * normSf(Math.abs(z)); }

  function wilson(k, n) {
    if (!n) return [NaN, NaN];
    var p = k / n, z2 = Z * Z, den = 1 + z2 / n;
    var center = (p + z2 / (2 * n)) / den;
    var half = Z * Math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den;
    return [Math.max(0, center - half), Math.min(1, center + half)];
  }
  function meanCI(counts) {
    var n = counts.length;
    if (n < 2) return [NaN, NaN];
    var sum = 0, i;
    for (i = 0; i < n; i++) sum += counts[i];
    var mean = sum / n, ss = 0;
    for (i = 0; i < n; i++) { var d = counts[i] - mean; ss += d * d; }
    var sd = Math.sqrt(ss / (n - 1));
    var half = Z * sd / Math.sqrt(n);
    return [mean - half, mean + half];
  }
  function zTest(k1, n1, k2, n2) {
    if (!n1 || !n2) return NaN;
    var p1 = k1 / n1, p2 = k2 / n2, p = (k1 + k2) / (n1 + n2);
    var se = Math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2));
    if (!se) return NaN;
    return twoSided((p2 - p1) / se);
  }
  function welchTest(a, b) {
    var n1 = a.length, n2 = b.length;
    if (n1 < 2 || n2 < 2) return NaN;
    function ms(arr) {
      var s = 0, i;
      for (i = 0; i < arr.length; i++) s += arr[i];
      var m = s / arr.length, ss = 0;
      for (i = 0; i < arr.length; i++) { var d = arr[i] - m; ss += d * d; }
      return [m, ss / (arr.length - 1)];
    }
    var r1 = ms(a), r2 = ms(b);
    var se = Math.sqrt(r1[1] / n1 + r2[1] / n2);
    if (!se) return NaN;
    return twoSided((r2[0] - r1[0]) / se);
  }
  function bhFdr(ps) {
    var m = ps.length, order = [], q = new Array(m), i;
    if (!m) return q;
    for (i = 0; i < m; i++) order.push({ p: ps[i], i: i });
    order.sort(function (a, b) { return a.p - b.p; });
    var prev = 1;
    for (i = m - 1; i >= 0; i--) {
      var v = Math.min(prev, order[i].p * m / (i + 1));
      q[order[i].i] = v;
      prev = v;
    }
    return q;
  }

  /* ---------- filtering / aggregation ---------- */
  function emptyAcc() {
    return { sessions: 0, txn: 0, users: new Set(), counts: new Map() };
  }
  function addTo(acc, u, t) {
    acc.sessions += 1;
    acc.txn += t;
    acc.users.add(u);
    acc.counts.set(u, (acc.counts.get(u) || 0) + 1);
  }
  function accStats(acc) {
    var n = acc.sessions, u = acc.users.size;
    var conv = n ? acc.txn / n : NaN;
    var ci = wilson(acc.txn, n);
    var counts = Array.from(acc.counts.values());
    var spu = u ? n / u : NaN;
    var sci = meanCI(counts);
    return {
      users: u, sessions: n, txn: acc.txn,
      conv: conv, convLow: ci[0], convHigh: ci[1],
      spu: spu, spuLow: sci[0], spuHigh: sci[1],
      reliable: u >= 30 && n >= 100,
      counts: counts
    };
  }

  function filteredIndexes(ignoreDim) {
    var key = [state.dateFrom, state.dateTo, state.city, state.device, state.age, state.group, ignoreDim || ""].join("|");
    if (cache[key]) return cache[key];
    var lo = dateIndex[state.dateFrom], hi = dateIndex[state.dateTo];
    if (lo == null) lo = 0;
    if (hi == null) hi = M.dates.length - 1;
    if (lo > hi) { var tmp = lo; lo = hi; hi = tmp; }
    var out = [], i;
    for (i = 0; i < S.d.length; i++) {
      var d = S.d[i];
      if (d < lo || d > hi) continue;
      if (ignoreDim !== "city" && state.city !== "all" && M.cities[S.c[i]] !== state.city) continue;
      if (ignoreDim !== "device" && state.device !== "all" && M.devices[S.v[i]] !== state.device) continue;
      if (ignoreDim !== "age" && state.age !== "all" && M.ages[S.a[i]] !== state.age) continue;
      if (state.group !== "all" && S.g[i] !== +state.group) continue;
      out.push(i);
    }
    cache[key] = out;
    return out;
  }

  function aggregate(idx) {
    var all = emptyAcc(), byGroup = [emptyAcc(), emptyAcc()], i;
    for (i = 0; i < idx.length; i++) {
      var j = idx[i], g = S.g[j], u = S.u[j], t = S.t[j];
      addTo(all, u, t);
      addTo(byGroup[g], u, t);
    }
    var groups = byGroup.map(accStats);
    return { all: accStats(all), groups: groups };
  }

  /* ---------- plot helpers ---------- */
  function layoutBase(extra) {
    var l = {
      font: { family: "Inter, -apple-system, Segoe UI, Roboto, Arial, sans-serif", size: 11.5, color: "#475467" },
      margin: { l: 54, r: 20, t: 18, b: 42 },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      hoverlabel: { bgcolor: "#111827", bordercolor: "#111827", font: { color: "#ffffff", size: 11.5 } },
      showlegend: false,
      xaxis: { showgrid: false, zeroline: false, linecolor: "#e7eaf1", tickcolor: "#e7eaf1", tickfont: { size: 11.5 }, automargin: true },
      yaxis: { showgrid: true, gridcolor: "#eef1f6", zeroline: false, linecolor: "rgba(0,0,0,0)", tickfont: { size: 11.5 }, automargin: true },
      bargap: 0.42,
      hovermode: "closest"
    };
    if (extra) Object.keys(extra).forEach(function (k) {
      if (extra[k] && typeof extra[k] === "object" && !Array.isArray(extra[k]) && l[k] && typeof l[k] === "object") {
        Object.keys(extra[k]).forEach(function (kk) { l[k][kk] = extra[k][kk]; });
      } else {
        l[k] = extra[k];
      }
    });
    return l;
  }
  function emptyLayout(msg, height) {
    return layoutBase({
      xaxis: { visible: false },
      yaxis: { visible: false },
      annotations: [{ text: msg, x: 0.5, y: 0.5, xref: "paper", yref: "paper", showarrow: false, font: { size: 12.5, color: "#98a2b3" } }]
    });
  }
  function plot(el, traces, layout) {
    Plotly.react(el, traces, layout, plotConfig);
  }
  function emptyPlot(el, msg) {
    plot(el, [], emptyLayout(msg));
  }
  function hexA(hex, a) {
    var r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
    return "rgba(" + r + "," + g + "," + b + "," + a + ")";
  }

  /* ---------- group charts ---------- */
  function groupBar(el, groups, metric, title, yTitle) {
    var xs = [], ys = [], plus = [], minus = [], texts = [], colors = [], custom = [];
    groups.forEach(function (g, i) {
      var st = g;
      var v = metric === "conv" ? st.conv : st.spu;
      var lo = metric === "conv" ? st.convLow : st.spuLow;
      var hi = metric === "conv" ? st.convHigh : st.spuHigh;
      xs.push(GROUPS[i]);
      ys.push(metric === "conv" ? v * 100 : v);
      plus.push(isFinite(hi) ? (metric === "conv" ? (hi - v) * 100 : hi - v) : 0);
      minus.push(isFinite(lo) ? (metric === "conv" ? (v - lo) * 100 : v - lo) : 0);
      texts.push(metric === "conv" ? pct(v) : n2(v));
      colors.push(GROUP_COLORS[i]);
      custom.push(
        "<b>Группа " + GROUPS[i] + "</b><br>" +
        (metric === "conv"
          ? "Конверсия: " + pct(v) + "<br>95\u00A0% ДИ: " + pct(lo) + " – " + pct(hi)
          : "Сессий на пользователя: " + n2(v) + "<br>95\u00A0% ДИ: " + n2(lo) + " – " + n2(hi)) +
        "<br>Сессий: " + n0(st.sessions) + "<br>Пользователей: " + n0(st.users)
      );
    });
    var trace = {
      type: "bar",
      x: xs,
      y: ys,
      marker: { color: colors, line: { width: 0 } },
      width: 0.46,
      text: texts,
      textposition: "outside",
      textfont: { size: 13, color: "#1f2937", family: "Inter, Segoe UI, Arial" },
      cliponaxis: false,
      error_y: {
        type: "data", array: plus, arrayminus: minus, symmetric: false,
        color: "#667085", thickness: 1.2, width: 6
      },
      customdata: custom,
      hovertemplate: "%{customdata}<extra></extra>"
    };
    var maxY = Math.max.apply(null, ys.map(function (y, i) {
      return metric === "conv" ? Math.min(100, y + plus[i]) : y + plus[i];
    }));
    var layout = layoutBase({
      margin: { l: 52, r: 16, t: 26, b: 34 },
      yaxis: {
        title: { text: yTitle, font: { size: 11, color: "#98a2b3" }, standoff: 12 },
        range: metric === "conv" ? [0, Math.max(100, maxY + 4)] : [0, maxY * 1.18],
        ticksuffix: metric === "conv" ? " %" : ""
      },
      xaxis: { tickfont: { size: 12.5, color: "#344054" } },
      showlegend: false
    });
    plot(el, [trace], layout);
  }

  /* ---------- slices ---------- */
  function dimList(dim) {
    return dim === "city" ? M.cities : dim === "device" ? M.devices : M.ages;
  }
  function dimSort(dim, values, acc) {
    var arr = values.slice();
    if (dim === "age") {
      arr.sort(function (a, b) { return AGE_ORDER.indexOf(a) - AGE_ORDER.indexOf(b); });
    } else if (dim === "device") {
      arr.sort(function (a, b) { return DEVICE_ORDER.indexOf(a) - DEVICE_ORDER.indexOf(b); });
    } else {
      arr.sort(function (a, b) {
        var sa = (acc[a][0].sessions + acc[a][1].sessions);
        var sb = (acc[b][0].sessions + acc[b][1].sessions);
        return sb - sa;
      });
      arr.sort(function (a, b) {
        var sa = a === "Не указан" ? 1 : a === "Прочие" ? 0.5 : 0;
        var sb = b === "Не указан" ? 1 : b === "Прочие" ? 0.5 : 0;
        return sa - sb;
      });
    }
    return arr;
  }
  function computeSlices(dim) {
    var idx = filteredIndexes(dim);
    var acc = {};
    var i;
    for (i = 0; i < idx.length; i++) {
      var j = idx[i], val = dimList(dim)[dim === "city" ? S.c[j] : dim === "device" ? S.v[j] : S.a[j]];
      if (!acc[val]) acc[val] = [emptyAcc(), emptyAcc()];
      addTo(acc[val][S.g[j]], S.u[j], S.t[j]);
    }
    var vals = dimSort(dim, Object.keys(acc), acc);
    var psConv = [], psSpu = [];
    var rows = vals.map(function (v) {
      var A = accStats(acc[v][0]), B = accStats(acc[v][1]);
      var pConv = zTest(acc[v][0].txn, acc[v][0].sessions, acc[v][1].txn, acc[v][1].sessions);
      var pSpu = welchTest(A.counts, B.counts);
      psConv.push(isFinite(pConv) ? pConv : 1);
      psSpu.push(isFinite(pSpu) ? pSpu : 1);
      return { value: v, A: A, B: B, pConv: pConv, pSpu: pSpu };
    });
    var qConv = bhFdr(psConv), qSpu = bhFdr(psSpu);
    rows.forEach(function (r, i) { r.qConv = qConv[i]; r.qSpu = qSpu[i]; });
    return rows;
  }
  function sliceChart(el, rows, dim, metric) {
    if (!rows.length) { emptyPlot(el, "Нет данных для выбранных фильтров"); return; }
    var xs = rows.map(function (r) { return r.value; });
    var ticktext = rows.map(function (r) {
      var bad = !r.A.reliable || !r.B.reliable;
      return r.value + (bad ? " *" : "");
    });
    var traceA = sliceTrace(rows, 0, metric, "Группа A", GROUP_COLORS[0]);
    var traceB = sliceTrace(rows, 1, metric, "Группа B", GROUP_COLORS[1]);
    var maxY = 0;
    rows.forEach(function (r) {
      [r.A, r.B].forEach(function (st) {
        var v = metric === "conv" ? st.conv * 100 : st.spu;
        var hi = metric === "conv" ? st.convHigh * 100 : st.spuHigh;
        if (isFinite(v)) maxY = Math.max(maxY, v);
        if (isFinite(hi)) maxY = Math.max(maxY, hi);
      });
    });
    var layout = layoutBase({
      margin: { l: 54, r: 16, t: 30, b: 64 },
      barmode: "group",
      bargap: 0.34,
      bargroupgap: 0.08,
      showlegend: true,
      legend: { orientation: "h", x: 0, y: 1.12, font: { size: 11.5 }, bgcolor: "rgba(0,0,0,0)" },
      xaxis: { ticktext: ticktext, tickvals: xs, tickangle: -18, tickfont: { size: 11.5, color: "#344054" } },
      yaxis: {
        title: { text: metric === "conv" ? "Конверсия, %" : "Сессий на пользователя", font: { size: 11, color: "#98a2b3" }, standoff: 12 },
        ticksuffix: metric === "conv" ? " %" : "",
        range: metric === "conv" ? [0, Math.max(100, maxY * 1.12)] : [0, maxY * 1.18]
      }
    });
    plot(el, [traceA, traceB], layout);
  }
  function sliceTrace(rows, gi, metric, name, color) {
    var ys = [], plus = [], minus = [], custom = [];
    rows.forEach(function (r) {
      var st = gi === 0 ? r.A : r.B;
      var v = metric === "conv" ? st.conv * 100 : st.spu;
      var lo = metric === "conv" ? st.convLow * 100 : st.spuLow;
      var hi = metric === "conv" ? st.convHigh * 100 : st.spuHigh;
      ys.push(isFinite(v) ? v : null);
      plus.push(isFinite(hi) && isFinite(v) ? hi - v : 0);
      minus.push(isFinite(lo) && isFinite(v) ? v - lo : 0);
      var p = metric === "conv" ? r.pConv : r.pSpu;
      var q = metric === "conv" ? r.qConv : r.qSpu;
      custom.push(
        "<b>" + esc(r.value) + "</b> · группа " + GROUPS[gi] +
        "<br>" + (metric === "conv" ? "Конверсия: " + pct(st.conv) : "Сессий на пользователя: " + n2(st.spu)) +
        "<br>95\u00A0% ДИ: " + (metric === "conv" ? pct(lo / 100) + " – " + pct(hi / 100) : n2(lo) + " – " + n2(hi)) +
        "<br>Сессий: " + n0(st.sessions) + " · пользователей: " + n0(st.users) +
        "<br>p-value: " + fmtP(p) + " · FDR: " + fmtP(q) +
        (st.reliable ? "" : "<br><i>малая выборка — оценка ненадёжна</i>")
      );
    });
    return {
      type: "bar", name: name, x: rows.map(function (r) { return r.value; }), y: ys,
      marker: { color: color, line: { width: 0 } },
      error_y: { type: "data", array: plus, arrayminus: minus, symmetric: false, color: hexA(color, 0.65), thickness: 1.1, width: 4 },
      customdata: custom,
      hovertemplate: "%{customdata}<extra></extra>"
    };
  }

  /* ---------- slice table ---------- */
  function sliceTable(rows, metric) {
    var el = document.getElementById("sliceTable");
    if (!el) return;
    if (!rows.length) { el.innerHTML = ""; return; }
    var isConv = metric === "conv";
    var unit = isConv ? ", %" : ", сес./чел.";
    var head = '<div class="table-title"><h3>Детали по срезам</h3>' +
      '<span>p-value с поправкой FDR · * малая выборка</span></div>' +
      '<div class="table-wrap"><table><thead><tr>' +
      '<th>Срез</th><th class="num">Сессии A / B</th>' +
      '<th class="num">A' + unit + '</th><th class="num">B' + unit + '</th>' +
      '<th class="num">B − A</th><th class="num">p (FDR)</th><th>Вывод</th>' +
      "</tr></thead><tbody>";
    var body = rows.map(function (r) {
      var p = isConv ? r.pConv : r.pSpu;
      var q = isConv ? r.qConv : r.qSpu;
      var reliable = r.A.reliable && r.B.reliable;
      var sig = reliable && isFinite(q) && q < 0.05;
      var av = isConv ? pct(r.A.conv, 2) : n2(r.A.spu);
      var bv = isConv ? pct(r.B.conv, 2) : n2(r.B.spu);
      var diff = isConv ? pp(r.B.conv - r.A.conv) : signed(r.B.spu - r.A.spu, 2);
      return '<tr class="' + (sig ? "sig" : "") + '">' +
        '<td><span class="metric-name">' + esc(r.value) + (reliable ? "" : " *") + "</span>" +
        (reliable ? "" : '<span class="test-note">малая выборка</span>') + "</td>" +
        '<td class="num">' + n0(r.A.sessions) + " / " + n0(r.B.sessions) + "</td>" +
        '<td class="num">' + av + "</td>" +
        '<td class="num">' + bv + "</td>" +
        '<td class="num">' + diff + "</td>" +
        '<td class="num"><b>' + fmtP(q) + "</b></td>" +
        '<td><span class="pill ' + (sig ? "sig" : "ns") + '">' +
        (sig ? "значимо" : "не значимо") + "</span></td>" +
        "</tr>";
    }).join("");
    el.innerHTML = head + body + "</tbody></table></div>";
  }

  /* ---------- KPIs ---------- */
  function setKpiUsers(st, groups) {
    document.getElementById("kpiUsers").textContent = n0(st.users);
    var gA = groups[0], gB = groups[1];
    document.getElementById("kpiUsersSub").innerHTML =
      '<span class="a">A</span> ' + n0(gA.users) + ' · <span class="b">B</span> ' + n0(gB.users);
    document.getElementById("kpiUsersFoot").innerHTML =
      "Сессий: <b>" + n0(st.sessions) + "</b> · 19 без группы исключены";
  }
  function setKpiConv(st, groups) {
    document.getElementById("kpiConv").textContent = pct(st.conv);
    var a = groups[0].conv, b = groups[1].conv;
    document.getElementById("kpiConvSub").innerHTML =
      '<span class="a">A</span> ' + pct(a) + ' · <span class="b">B</span> ' + pct(b);
    var diff = b - a;
    var p = zTest(groups[0].txn, groups[0].sessions, groups[1].txn, groups[1].sessions);
    document.getElementById("kpiConvFoot").innerHTML =
      (isFinite(diff) ? "B − A: <b>" + pp(diff) + "</b> " : "") + pBadge(p);
  }
  function setKpiP(groups) {
    var p = zTest(groups[0].txn, groups[0].sessions, groups[1].txn, groups[1].sessions);
    document.getElementById("kpiP").textContent = fmtP(p);
    document.getElementById("kpiPSub").textContent = "Z-тест для двух пропорций";
    document.getElementById("kpiPFoot").innerHTML =
      pBadge(p) + ' <span style="color:#98a2b3">α = 0,05</span>';
  }
  function setKpiSpu(st, groups) {
    document.getElementById("kpiSpu").textContent = n2(st.spu);
    var a = groups[0].spu, b = groups[1].spu;
    document.getElementById("kpiSpuSub").innerHTML =
      '<span class="a">A</span> ' + n2(a) + ' · <span class="b">B</span> ' + n2(b);
    var p = welchTest(groups[0].counts, groups[1].counts);
    var diff = b - a;
    document.getElementById("kpiSpuFoot").innerHTML =
      (isFinite(diff) ? "B − A: <b>" + signed(diff, 2) + "</b> " : "") +
      '<span class="badge ' + (isFinite(p) && p < 0.05 ? "sig" : "ns") + '">Welch p ' + fmtP(p) + "</span>";
  }

  /* ---------- tests table ---------- */
  function renderTests() {
    var tb = document.getElementById("testsBody");
    var rows = M.tests.map(function (t) {
      var isPct = t.metric.indexOf("conversion") >= 0;
      var a = isPct ? pct(t.value_a, 2) : n2(t.value_a);
      var b = isPct ? pct(t.value_b, 2) : n2(t.value_b);
      var diff = isPct ? pp(t.diff_abs) : signed(t.diff_abs, 2);
      var lift = isFinite(t.lift_pct) ? (t.lift_pct > 0 ? "+" : "") + nf1.format(t.lift_pct * 100) + "\u00A0%" : "—";
      return (
        '<tr class="' + (t.significant ? "sig" : "") + '">' +
        '<td><span class="metric-name">' + esc(t.metric_name) + '</span>' +
        '<span class="test-note">' + esc(t.test) + "</span></td>" +
        '<td class="num">' + a + "</td>" +
        '<td class="num">' + b + "</td>" +
        '<td class="num">' + diff + '<span class="test-note">' + lift + " к A</span></td>" +
        '<td class="num"><b>' + fmtP(t.p_value) + "</b></td>" +
        '<td><span class="pill ' + (t.significant ? "sig" : "ns") + '">' +
        (t.significant ? "значимо" : "не значимо") + "</span>" +
        '<span class="test-note">' + esc(t.conclusion) + "</span></td>" +
        "</tr>"
      );
    });
    tb.innerHTML = rows.join("");
  }

  /* ---------- A/B render ---------- */
  function renderAB() {
    var idx = filteredIndexes();
    var agg = aggregate(idx);
    var st = agg.all, g = agg.groups;
    setKpiUsers(st, g);
    setKpiConv(st, g);
    setKpiP(g);
    setKpiSpu(st, g);
    document.getElementById("rowsChip").textContent =
      n0(st.sessions) + " сессий · " + n0(st.users) + " польз.";

    if (!st.sessions) {
      emptyPlot(document.getElementById("chartConv"), "Нет сессий за выбранный период");
      emptyPlot(document.getElementById("chartSpu"), "Нет сессий за выбранный период");
    } else {
      groupBar(document.getElementById("chartConv"), g, "conv", "Конверсия", "Конверсия, %");
      groupBar(document.getElementById("chartSpu"), g, "spu", "Сессии", "Сессий на пользователя");
    }
    var dimName = state.dim === "city" ? "городам" : state.dim === "device" ? "устройствам" : "возрастным группам";
    document.getElementById("sliceSubtitle").textContent =
      (state.metric === "conv" ? "Конверсия сессии в транзакцию" : "Сессии на пользователя") + " по " + dimName;

    var both = g[0].sessions > 0 && g[1].sessions > 0;
    var pConv = both ? zTest(g[0].txn, g[0].sessions, g[1].txn, g[1].sessions) : NaN;
    var pSpu = both ? welchTest(g[0].counts, g[1].counts) : NaN;
    document.getElementById("convCardSub").innerHTML = both
      ? "Доля сессий с транзакцией · B − A <b>" + pp(g[1].conv - g[0].conv) + "</b> · p = <b>" + fmtP(pConv) + "</b>"
      : "Доля сессий с транзакцией · выберите обе группы для сравнения";
    document.getElementById("spuCardSub").innerHTML = both
      ? "Завершённые сессии / уникальные пользователи · B − A <b>" + signed(g[1].spu - g[0].spu, 2) + "</b> · Welch p = <b>" + fmtP(pSpu) + "</b>"
      : "Завершённые сессии / уникальные пользователи · выберите обе группы";

    var sliceRows = computeSlices(state.dim);
    sliceChart(document.getElementById("chartSlices"), sliceRows, state.dim, state.metric);
    sliceTable(sliceRows, state.metric);
    renderActiveFilters();

    var metaParts = ["A/B-тест", "период " + dateRu(state.dateFrom) + " — " + dateRu(state.dateTo)];
    if (state.city !== "all") metaParts.push("город: " + state.city);
    if (state.device !== "all") metaParts.push("устройство: " + state.device);
    if (state.age !== "all") metaParts.push("возраст: " + state.age);
    metaParts.push("группа: " + (state.group === "all" ? "A и B" : state.group === "0" ? "A" : "B"));
    metaParts.push(n0(st.sessions) + " сессий, " + n0(st.users) + " пользователей");
    setPrintMeta(metaParts.join(" · "));
  }

  /* ---------- forecast ---------- */
  function renderForecast() {
    var rows = M.forecast;
    if (!rows.length) { emptyPlot(document.getElementById("chartForecast"), "Нет данных прогноза"); return; }
    var lastHist = -1, i;
    for (i = 0; i < rows.length; i++) if (!rows[i].is_forecast) lastHist = i;
    if (lastHist < 0) lastHist = Math.max(0, rows.length - 15);
    var start = state.range > 0 ? Math.max(0, lastHist - state.range + 1) : 0;
    var hist = rows.slice(start, lastHist + 1);
    var fut = rows.slice(lastHist + 1);

    var shapes = [];
    hist.forEach(function (r, k) {
      if (r.dow >= 6) {
        var next = k + 1 < hist.length ? hist[k + 1].d : r.d;
        shapes.push({
          type: "rect", xref: "x", yref: "paper", x0: r.d, x1: next,
          y0: 0, y1: 1, fillcolor: "rgba(15,23,42,0.035)", line: { width: 0 }, layer: "below"
        });
      }
    });
    if (fut.length && hist.length) {
      shapes.push({
        type: "line", xref: "x", yref: "paper",
        x0: hist[hist.length - 1].d, x1: hist[hist.length - 1].d,
        y0: 0, y1: 1, line: { color: "#cbd5e1", width: 1.2, dash: "dot" }
      });
    }

    var fcX = [], fcY = [], loY = [], hiY = [], fcText = [];
    if (hist.length && fut.length) {
      var last = hist[hist.length - 1];
      fcX.push(last.d); fcY.push(last.fact); loY.push(last.fact); hiY.push(last.fact); fcText.push("");
      fut.forEach(function (r) {
        fcX.push(r.d); fcY.push(r.forecast); loY.push(r.lo); hiY.push(r.hi);
        fcText.push("прогноз " + n0(r.forecast));
      });
    }

    var traces = [];
    if (fcX.length) {
      traces.push({
        type: "scatter", mode: "lines", x: fcX, y: loY, line: { width: 0 },
        hoverinfo: "skip", showlegend: false
      });
      traces.push({
        type: "scatter", mode: "lines", x: fcX, y: hiY, line: { width: 0 },
        fill: "tonexty", fillcolor: "rgba(51,92,255,0.13)",
        name: "90\u00A0% интервал", hoverinfo: "skip", showlegend: true
      });
      traces.push({
        type: "scatter", mode: "lines", x: fcX, y: fcY,
        name: "Прогноз", line: { color: "#ff7a45", width: 2.6, dash: "dash" },
        customdata: fcText,
        hovertemplate: "%{x|%d.%m.%Y}<br><b>%{customdata}</b><extra></extra>"
      });
    }
    traces.push({
      type: "scatter", mode: "lines", x: hist.map(function (r) { return r.d; }), y: hist.map(function (r) { return r.model; }),
      name: "Модель (fit)", line: { color: "#335cff", width: 1.5, dash: "dot" }, opacity: 0.9,
      hovertemplate: "%{x|%d.%m.%Y}<br>модель: %{y:,.0f}<extra></extra>"
    });
    traces.push({
      type: "scatter", mode: "lines", x: hist.map(function (r) { return r.d; }), y: hist.map(function (r) { return r.fact; }),
      name: "Факт", line: { color: "#0b1220", width: 2.2 },
      hovertemplate: "%{x|%d.%m.%Y}<br><b>факт: %{y:,.0f}</b><extra></extra>"
    });

    var layout = layoutBase({
      margin: { l: 58, r: 18, t: 38, b: 42 },
      showlegend: true,
      legend: { orientation: "h", x: 0, y: 1.14, font: { size: 11.5 }, bgcolor: "rgba(0,0,0,0)" },
      hovermode: "x unified",
      shapes: shapes,
      xaxis: {
        type: "date", showgrid: false, linecolor: "#e7eaf1",
        tickformat: "%d.%m", dtick: state.range > 0 && state.range <= 30 ? 86400000 * 3 : 86400000 * 7,
        tickfont: { size: 11 }
      },
      yaxis: {
        title: { text: "Визиты в день", font: { size: 11, color: "#98a2b3" }, standoff: 12 },
        gridcolor: "#eef1f6", separatethousands: true, rangemode: "tozero"
      },
      annotations: fut.length && hist.length ? [{
        x: hist[hist.length - 1].d, y: 1.035, xref: "x", yref: "paper",
        text: "прогноз →", showarrow: false, xanchor: "left",
        font: { size: 10, color: "#98a2b3" }
      }] : []
    });
    plot(document.getElementById("chartForecast"), traces, layout);

    // KPIs and table
    var fc = fut.map(function (r) { return r.forecast; }).filter(function (v) { return isFinite(v); });
    var total = fc.reduce(function (s, v) { return s + v; }, 0);
    var mean = fc.length ? total / fc.length : NaN;
    var sel = M.models.filter(function (m) { return m.is_selected; })[0] || M.models[0];
    document.getElementById("fcTotal").textContent = n0(total);
    document.getElementById("fcTotalSub").textContent = fc.length + " дней · " + (M.model_name || "");
    document.getElementById("fcMean").textContent = n0(mean);
    document.getElementById("fcMeanSub").textContent = "среднее по горизонту";
    document.getElementById("fcMape").textContent = sel ? nf1.format(sel.mape_mean) + "\u00A0%" : "—";
    document.getElementById("fcMapeSub").textContent = sel ? "MAE " + n0(sel.mae_mean) + " · RMSE " + n0(sel.rmse_mean) : "";
    document.getElementById("fcHorizon").textContent = fc.length + " дней";
    document.getElementById("fcHorizonSub").textContent = fut.length ? dateRu(fut[0].d) + " — " + dateRu(fut[fut.length - 1].d) : "—";
    document.getElementById("modelTag").textContent = sel ? sel.model : "—";

    var tb = document.getElementById("modelsBody");
    tb.innerHTML = M.models.map(function (m) {
      return '<tr class="' + (m.is_selected ? "sig" : "") + '">' +
        '<td><span class="metric-name">' + esc(m.model) + "</span></td>" +
        '<td class="num">' + nf2.format(m.mape_mean) + " %</td>" +
        '<td class="num">' + n0(m.mae_mean) + "</td>" +
        '<td class="num">' + n0(m.rmse_mean) + "</td>" +
        '<td><span class="pill ' + (m.is_selected ? "sig" : "ns") + '">' +
        (m.is_selected ? "выбрана" : "—") + "</span></td></tr>";
    }).join("");

    var fbody = document.getElementById("forecastDaysBody");
    fbody.innerHTML = fut.map(function (r) {
      return '<tr class="' + (r.dow >= 6 ? "weekend" : "") + '">' +
        "<td>" + dateRu(r.d) + "</td>" +
        "<td>" + (DOW[r.dow - 1] || "—") + "</td>" +
        '<td class="num"><b>' + n0(r.forecast) + "</b></td>" +
        '<td class="num">' + n0(r.lo) + " – " + n0(r.hi) + "</td>" +
        "</tr>";
    }).join("") +
      '<tr class="total-row"><td>Итого</td><td>' + fc.length + " дней</td>" +
      '<td class="num">' + n0(total) + '</td><td class="num">в среднем ' + n0(mean) + " / день</td></tr>";
    setPrintMeta("Прогноз посещаемости · " +
      (fut.length ? dateRu(fut[0].d) + " — " + dateRu(fut[fut.length - 1].d) : "нет данных") +
      " · модель " + (sel ? sel.model : "—"));
  }

  /* ---------- filters UI ---------- */
  function fillSelect(id, values, allLabel, special) {
    var sel = document.getElementById(id);
    var html = '<option value="all">' + allLabel + "</option>";
    values.forEach(function (v) {
      html += '<option value="' + esc(v) + '">' + esc(v) + "</option>";
    });
    sel.innerHTML = html;
  }
  function cityValues() {
    var counts = {};
    M.cities.forEach(function (c) { counts[c] = 0; });
    for (var i = 0; i < S.c.length; i++) counts[M.cities[S.c[i]]]++;
    var arr = M.cities.slice().sort(function (a, b) { return counts[b] - counts[a]; });
    arr.sort(function (a, b) {
      var sa = a === "Не указан" ? 1 : a === "Прочие" ? 0.5 : 0;
      var sb = b === "Не указан" ? 1 : b === "Прочие" ? 0.5 : 0;
      return sa - sb;
    });
    return arr;
  }
  function initFilters() {
    fillSelect("cityFilter", cityValues(), "Все города");
    fillSelect("deviceFilter", DEVICE_ORDER.filter(function (d) { return M.devices.indexOf(d) >= 0; }), "Все устройства");
    fillSelect("ageFilter", AGE_ORDER.filter(function (a) { return M.ages.indexOf(a) >= 0; }), "Все возрасты");
    var from = document.getElementById("dateFrom"), to = document.getElementById("dateTo");
    from.min = M.dates[0]; from.max = M.dates[M.dates.length - 1];
    to.min = M.dates[0]; to.max = M.dates[M.dates.length - 1];
    from.value = state.dateFrom; to.value = state.dateTo;
    var pseg = document.getElementById("periodSeg");
    if (pseg && M.period_presets) {
      pseg.innerHTML = M.period_presets.map(function (p) {
        return '<button type="button" data-preset="' + p.key + '">' + esc(p.label) + "</button>";
      }).join("");
    }
    syncPeriodPreset();
  }
  function setActive(container, attr, value) {
    Array.prototype.forEach.call(document.querySelectorAll("#" + container + " button"), function (b) {
      b.classList.toggle("active", b.getAttribute(attr) === String(value));
    });
  }
  function clearCache() { cache = {}; }

  function syncPeriodPreset() {
    var seg = document.getElementById("periodSeg");
    if (!seg) return;
    var current = (M.period_presets || []).filter(function (p) {
      return p.from === state.dateFrom && p.to === state.dateTo;
    })[0];
    Array.prototype.forEach.call(seg.querySelectorAll("button"), function (b) {
      b.classList.toggle("active", !!current && b.getAttribute("data-preset") === current.key);
    });
  }
  function setDateRange(from, to) {
    state.dateFrom = from;
    state.dateTo = to;
    document.getElementById("dateFrom").value = from;
    document.getElementById("dateTo").value = to;
    syncPeriodPreset();
  }
  function applyFilterDefaults() {
    state.city = "all";
    state.device = "all";
    state.age = "all";
    state.group = "all";
    document.getElementById("cityFilter").value = "all";
    document.getElementById("deviceFilter").value = "all";
    document.getElementById("ageFilter").value = "all";
    setActive("groupSeg", "data-group", "all");
    setDateRange(M.dates[0], M.dates[M.dates.length - 1]);
  }
  function renderActiveFilters() {
    var el = document.getElementById("activeFilters");
    if (!el) return;
    var chips = [];
    if (state.dateFrom !== M.dates[0] || state.dateTo !== M.dates[M.dates.length - 1]) {
      chips.push({ f: "period", text: "Период: " + dateShort(state.dateFrom) + "–" + dateShort(state.dateTo) });
    }
    if (state.city !== "all") chips.push({ f: "city", text: "Город: " + state.city });
    if (state.device !== "all") chips.push({ f: "device", text: "Устройство: " + state.device });
    if (state.age !== "all") chips.push({ f: "age", text: "Возраст: " + state.age });
    if (state.group !== "all") chips.push({ f: "group", text: "Группа: " + (state.group === "0" ? "A" : "B") });
    if (!chips.length) {
      el.hidden = true;
      el.innerHTML = "";
      return;
    }
    el.hidden = false;
    el.innerHTML = '<span class="label">Активные фильтры</span>' +
      chips.map(function (c) {
        return '<span class="chip filter-chip">' + esc(c.text) +
          '<button type="button" data-filter="' + c.f + '" aria-label="Убрать фильтр">×</button></span>';
      }).join("") +
      '<button class="chip-clear" type="button" id="clearFiltersChip">Сбросить всё</button>';
  }
  function clearFilters() {
    applyFilterDefaults();
    clearCache();
    renderAB();
    showToast("Фильтры очищены");
  }
  function removeFilter(name) {
    if (name === "period") {
      setDateRange(M.dates[0], M.dates[M.dates.length - 1]);
    } else if (name === "group") {
      state.group = "all";
      setActive("groupSeg", "data-group", "all");
    } else {
      state[name] = "all";
      var map = { city: "cityFilter", device: "deviceFilter", age: "ageFilter" };
      if (map[name]) document.getElementById(map[name]).value = "all";
    }
    clearCache();
    renderAB();
    showToast("Фильтр снят");
  }
  function exportCurrent() {
    if (state.tab === "ab") {
      var idx = filteredIndexes();
      if (!idx.length) { showToast("Нет данных для экспорта"); return; }
      var rows = [["Дата", "Группа", "Город", "Устройство", "Возраст", "Транзакция", "ID пользователя"]];
      idx.forEach(function (j) {
        rows.push([
          M.dates[S.d[j]], GROUPS[S.g[j]], M.cities[S.c[j]], M.devices[S.v[j]],
          M.ages[S.a[j]], S.t[j] ? 1 : 0, (M.users && M.users[S.u[j]]) || S.u[j]
        ]);
      });
      downloadCsv("ab_sessions_" + state.dateFrom + "_" + state.dateTo + ".csv", rows);
      showToast("Скачано строк: " + n0(idx.length));
    } else {
      var fut = M.forecast.filter(function (r) { return r.is_forecast; });
      if (!fut.length) { showToast("Нет данных прогноза"); return; }
      var rows2 = [["Дата", "Прогноз", "Нижняя граница 90 %", "Верхняя граница 90 %"]];
      fut.forEach(function (r) { rows2.push([r.d, r.forecast, r.lo, r.hi]); });
      downloadCsv("traffic_forecast.csv", rows2);
      showToast("Прогноз выгружен: " + fut.length + " дней");
    }
  }

  function bind() {
    document.getElementById("dateFrom").addEventListener("change", function () {
      state.dateFrom = this.value || M.dates[0];
      if (state.dateFrom > state.dateTo) {
        state.dateTo = state.dateFrom;
        document.getElementById("dateTo").value = state.dateTo;
      }
      syncPeriodPreset();
      clearCache(); renderAB();
    });
    document.getElementById("dateTo").addEventListener("change", function () {
      state.dateTo = this.value || M.dates[M.dates.length - 1];
      if (state.dateTo < state.dateFrom) {
        state.dateFrom = state.dateTo;
        document.getElementById("dateFrom").value = state.dateFrom;
      }
      syncPeriodPreset();
      clearCache(); renderAB();
    });
    [["cityFilter", "city"], ["deviceFilter", "device"], ["ageFilter", "age"]].forEach(function (p) {
      document.getElementById(p[0]).addEventListener("change", function () {
        state[p[1]] = this.value; clearCache(); renderAB();
      });
    });
    document.getElementById("periodSeg").addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      var preset = (M.period_presets || []).filter(function (p) { return p.key === b.getAttribute("data-preset"); })[0];
      if (!preset) return;
      setDateRange(preset.from, preset.to);
      clearCache(); renderAB();
    });
    document.getElementById("clearFiltersBtn").addEventListener("click", clearFilters);
    document.getElementById("activeFilters").addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      if (b.id === "clearFiltersChip") { clearFilters(); return; }
      var name = b.getAttribute("data-filter");
      if (name) removeFilter(name);
    });
    document.getElementById("exportBtn").addEventListener("click", exportCurrent);
    document.getElementById("printBtn").addEventListener("click", function () { window.print(); });
    document.getElementById("groupSeg").addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      state.group = b.getAttribute("data-group");
      setActive("groupSeg", "data-group", state.group);
      clearCache(); renderAB();
    });
    document.getElementById("dimSeg").addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      state.dim = b.getAttribute("data-dim");
      setActive("dimSeg", "data-dim", state.dim);
      renderAB();
    });
    document.getElementById("metricSeg").addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      state.metric = b.getAttribute("data-metric");
      setActive("metricSeg", "data-metric", state.metric);
      renderAB();
    });
    document.getElementById("rangeSeg").addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      state.range = +b.getAttribute("data-range");
      setActive("rangeSeg", "data-range", state.range);
      renderForecast();
    });
    document.querySelectorAll(".nav-item").forEach(function (b) {
      b.addEventListener("click", function () { switchTab(b.getAttribute("data-tab")); });
    });
    document.getElementById("resetBtn").addEventListener("click", reset);
    window.addEventListener("resize", function () {
      ["chartConv", "chartSpu", "chartSlices", "chartForecast"].forEach(function (id) {
        var el = document.getElementById(id);
        if (el && el.offsetParent !== null) Plotly.Plots.resize(el);
      });
    });
  }

  function switchTab(tab, silent) {
    state.tab = tab;
    if (!silent && window.history && history.replaceState) {
      history.replaceState(null, "", "#" + tab);
    }
    document.querySelectorAll(".nav-item").forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-tab") === tab);
    });
    document.getElementById("abView").hidden = tab !== "ab";
    document.getElementById("forecastView").hidden = tab !== "forecast";
    var exportLabel = document.getElementById("exportLabel");
    if (exportLabel) exportLabel.textContent = tab === "ab" ? "CSV" : "CSV прогноза";
    if (tab === "ab") {
      document.getElementById("pageTitle").textContent = "A/B-тест: конверсия и вовлечённость";
      document.getElementById("pageSubtitle").textContent = "Сравнение групп A и B по конверсии в транзакцию и сессиям на пользователя";
      renderAB();
    } else {
      document.getElementById("pageTitle").textContent = "Прогноз посещаемости";
      document.getElementById("pageSubtitle").textContent = "Ежедневный трафик, модель Holt-Winters и прогноз на 14 дней";
      renderForecast();
      setTimeout(function () {
        ["chartForecast"].forEach(function (id) { Plotly.Plots.resize(document.getElementById(id)); });
      }, 30);
    }
  }

  function reset() {
    applyFilterDefaults();
    state.dim = "city"; state.metric = "conv"; state.range = 90;
    setActive("dimSeg", "data-dim", "city");
    setActive("metricSeg", "data-metric", "conv");
    setActive("rangeSeg", "data-range", 90);
    syncPeriodPreset();
    clearCache();
    if (state.tab === "ab") renderAB(); else renderForecast();
    showToast("Дашборд сброшен");
  }

  function init() {
    document.getElementById("generatedAt").textContent = M.generated_at || "—";
    var tp = M.test_period || { from: M.dates[0], to: M.dates[M.dates.length - 1] };
    var foot = document.querySelector(".sidebar-foot");
    if (foot) {
      foot.innerHTML =
        '<div class="label">Период теста</div>' +
        '<div class="value"><span class="dot"></span>' + dateShort(tp.from) + " — " + dateRu(tp.to) + "</div>" +
        '<div class="value" style="margin-top:5px">' + n0(M.totals.users) + " пользователей<br>" + n0(M.totals.sessions) + " сессий</div>";
    }
    initFilters();
    bind();
    renderTests();
    if ((location.hash || "").replace("#", "") === "forecast") {
      switchTab("forecast", true);
    } else {
      renderAB();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
