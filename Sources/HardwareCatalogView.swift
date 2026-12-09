import SwiftUI

struct HardwareCatalogView: View {
    @State private var selectedVendor: GPUVendor? = nil
    @State private var searchText: String = ""

    private var filteredGPUs: [GPUCardSpec] {
        CatalogData.gpus.filter { gpu in
            let vendorMatch = (selectedVendor == nil || gpu.vendor == selectedVendor)
            let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let textMatch = q.isEmpty || gpu.name.lowercased().contains(q) || gpu.vendor.rawValue.lowercased().contains(q) || gpu.notes.lowercased().contains(q)
            return vendorMatch && textMatch
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // 顶部筛选栏
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("公开 AI 算力卡硬件规格库")
                        .font(.title2.bold())
                    Text("覆盖 NVIDIA、华为昇腾、天数智芯、寒武纪、海光 DCU、沐曦 MetaX 等主流公开计算卡规格参数。")
                        .font(.subheadline)
                        .foregroundColor(.secondary)
                }
                Spacer()
                Picker("厂商", selection: $selectedVendor) {
                    Text("全部厂商").tag(GPUVendor?.none)
                    ForEach(GPUVendor.allCases) { v in
                        Text(v.rawValue).tag(Optional(v))
                    }
                }
                .frame(width: 170)

                TextField("搜索型号...", text: $searchText)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 180)
            }
            .padding([.horizontal, .top], 20)

            // 表格内容
            ScrollView {
                VStack(spacing: 10) {
                    ForEach(filteredGPUs) { gpu in
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text(gpu.name)
                                    .font(.headline)
                                Text(gpu.vendor.rawValue)
                                    .font(.caption2.bold())
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background(Color.accentColor.opacity(0.12))
                                    .foregroundColor(.accentColor)
                                    .cornerRadius(4)
                                Spacer()
                                if gpu.supportsNativeFP4 {
                                    tagBadge("原生 FP4", color: .purple)
                                }
                                if gpu.supportsNativeFP8 {
                                    tagBadge("原生 FP8", color: .blue)
                                } else {
                                    tagBadge("FP16 / INT8", color: .gray)
                                }
                                if let url = URL(string: gpu.sourceURL) {
                                    Link(destination: url) {
                                        Label("规格来源", systemImage: "link")
                                            .font(.caption)
                                    }
                                }
                            }

                            HStack(spacing: 14) {
                                metricCell("单卡显存", "\(Int(gpu.vramGB)) GB (\(gpu.memoryType))")
                                metricCell("显存带宽", String(format: "%.0f GB/s", gpu.memoryBandwidthGBs))
                                metricCell("FP16/BF16", String(format: "%.0f TFLOPS", gpu.fp16TFLOPS))
                                metricCell("FP8/INT8", String(format: "%.0f TOPS", gpu.fp8OrInt8TOPS))
                                metricCell("机内互联", gpu.intraNodeInterconnect)
                                metricCell("TDP 功耗", "\(gpu.tdpWatts) W")
                                metricCell("官方价格", gpu.officialPriceLabel, muted: gpu.officialPriceLabel == "无官方资料")
                            }

                            Text(gpu.notes)
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                        .padding(14)
                        .background(Color(nsColor: .controlBackgroundColor))
                        .cornerRadius(10)
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 20)
            }
        }
        .background(Color(nsColor: .underPageBackgroundColor))
    }

    private func metricCell(_ title: String, _ value: String, muted: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundColor(.secondary)
            Text(value)
                .font(muted ? .caption : .caption.bold().monospacedDigit())
                .foregroundColor(muted ? .secondary : .primary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func tagBadge(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.bold())
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.14))
            .foregroundColor(color)
            .cornerRadius(4)
    }
}
