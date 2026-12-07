import SwiftUI

struct BenchmarkCardsView: View {
    var onLoadPreset: (PublicBenchmarkCard) -> Void

    @State private var filterText: String = ""

    private var filteredCards: [PublicBenchmarkCard] {
        if filterText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return CatalogData.benchmarkCards
        }
        let q = filterText.lowercased()
        return CatalogData.benchmarkCards.filter {
            $0.title.lowercased().contains(q) ||
            $0.gpuName.lowercased().contains(q) ||
            $0.quantizationAndEngine.lowercased().contains(q)
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                // 顶部说明栏
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("DeepSeek-V4-Flash 单台服务器/一体机 公开性能卡片")
                            .font(.title2.bold())
                        Text("收录 NVIDIA H20、RTX PRO 6000、L20、RTX 5090、RTX 4090 与华为昇腾 910B / 910C 单台 4 卡或 8 卡公开测试报告结论，每张卡片均附原始报告链接。")
                            .font(.subheadline)
                            .foregroundColor(.secondary)
                    }
                    Spacer()
                    TextField("搜索显卡（如 H20 / 910B / 5090）", text: $filterText)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 240)
                }

                // 卡片列表
                LazyVStack(spacing: 16) {
                    ForEach(filteredCards) { card in
                        benchmarkCardView(card)
                    }
                }
            }
            .padding(20)
        }
        .background(Color(nsColor: .underPageBackgroundColor))
    }

    private func benchmarkCardView(_ card: PublicBenchmarkCard) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            // 卡片头部
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(card.title)
                            .font(.title3.bold())
                        Text(card.badgeText)
                            .font(.caption2.bold())
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(card.isMeasured ? Color.green.opacity(0.15) : Color.orange.opacity(0.15))
                            .foregroundColor(card.isMeasured ? .green : .orange)
                            .cornerRadius(5)
                    }
                    Text("\(card.subtitle)  ·  总显存 \(card.totalVRAMLabel)")
                        .font(.subheadline)
                        .foregroundColor(.secondary)
                }
                Spacer()
                Button {
                    onLoadPreset(card)
                } label: {
                    Label("载入到计算器", systemImage: "arrow.right.circle.fill")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
            }

            // 部署引擎与量化标签
            HStack(spacing: 8) {
                Image(systemName: "gearshape.2")
                    .foregroundColor(.accentColor)
                Text(card.quantizationAndEngine)
                    .font(.caption)
                    .foregroundColor(.primary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color.accentColor.opacity(0.08))
            .cornerRadius(6)

            // 核心亮点结论
            Text(card.summaryHighlight)
                .font(.subheadline)
                .foregroundColor(.primary)
                .fixedSize(horizontal: false, vertical: true)

            // 性能数据表格
            VStack(spacing: 0) {
                HStack {
                    Text("并发场景").frame(width: 115, alignment: .leading)
                    Text("输入 / 输出").frame(width: 125, alignment: .leading)
                    Text("上下文窗口").frame(width: 105, alignment: .leading)
                    Text("首字延迟 TTFT").frame(width: 145, alignment: .leading)
                    Text("单字延迟 TPOT/ITL").frame(width: 155, alignment: .leading)
                    Text("输出吞吐").frame(maxWidth: .infinity, alignment: .trailing)
                }
                .font(.caption.bold())
                .foregroundColor(.secondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(Color(nsColor: .windowBackgroundColor))

                Divider()

                ForEach(Array(card.dataPoints.enumerated()), id: \.element.id) { idx, row in
                    HStack {
                        Text(row.concurrencyLabel).fontWeight(.medium).frame(width: 115, alignment: .leading)
                        Text(row.inputOutputLabel).frame(width: 125, alignment: .leading)
                        Text(row.contextLabel).frame(width: 105, alignment: .leading)
                        Text(row.ttftLabel).frame(width: 145, alignment: .leading)
                        Text(row.tpotOrItlLabel).frame(width: 155, alignment: .leading)
                        Text(row.throughputLabel).fontWeight(.semibold).foregroundColor(.accentColor).frame(maxWidth: .infinity, alignment: .trailing)
                    }
                    .font(.caption.monospacedDigit())
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(idx % 2 == 1 ? Color.gray.opacity(0.05) : Color.clear)
                }
            }
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.gray.opacity(0.22), lineWidth: 1))
            .cornerRadius(8)

            // 备注与公开报告链接
            HStack(alignment: .top) {
                Text("备注：\(card.caveatNote)")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 16)
                if let url = URL(string: card.sourceURL) {
                    Link(destination: url) {
                        Label("查看原报告：\(card.sourceTitle)", systemImage: "safari")
                            .font(.caption)
                            .lineLimit(1)
                    }
                }
            }
        }
        .padding(16)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(12)
        .shadow(color: .black.opacity(0.05), radius: 4, y: 2)
    }
}
