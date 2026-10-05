import SorokaMetrics
import SwiftUI

struct MainView: View {
    var body: some View {
        TabView {
            Tab("Качество", systemImage: "gauge.with.dots.needle.33percent") { QualityView() }
            Tab("Звонки", systemImage: "phone") { CallsView() }
        }
    }
}

/// Local-only latency metrics (P50/P95) for the current session.
struct QualityView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let rows = model.metrics.keys.sorted().map { MetricRow(key: $0, summary: model.metrics[$0]!) }
        VStack(alignment: .leading) {
            Text("Модель: \(model.modelDescription)").font(.callout).foregroundStyle(.secondary)
            Table(rows) {
                TableColumn("Метрика", value: \.key)
                TableColumn("n") { Text("\($0.summary.count)").monospacedDigit() }.width(50)
                TableColumn("P50, мс") { Text($0.summary.p50, format: .number.precision(.fractionLength(1))).monospacedDigit() }.width(80)
                TableColumn("P95, мс") { Text($0.summary.p95, format: .number.precision(.fractionLength(1))).monospacedDigit() }.width(80)
                TableColumn("Бюджет P95") { row in
                    if let budget = Metric(rawValue: row.key).flatMap({ PerfBudgets.all[$0] }) {
                        Text(budget.p95, format: .number).foregroundStyle(row.summary.p95 > budget.p95 ? .red : .secondary)
                    }
                }.width(90)
            }
        }
        .padding()
    }
}

struct MetricRow: Identifiable {
    let key: String
    let summary: LatencyHistogram.Summary
    var id: String { key }
}
