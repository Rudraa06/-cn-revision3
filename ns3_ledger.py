"""
ns3_ledger.py - ns-3 Python simulation template (run under ns-3).
Reproduces section VII-I: dynamic topology, OLSR multihop, 802.11g, mobility.
"""
import ns.core, ns.network, ns.wifi, ns.mobility, ns.olsr, ns.internet, ns.applications

def build(n_nodes=10, seed=1, loss=0.2, sim_time=140.0):
    ns.core.RngSeedManager.SetSeed(seed)
    nodes = ns.network.NodeContainer()
    nodes.Create(n_nodes)
    mobility = ns.mobility.MobilityHelper()
    mobility.SetPositionAllocator("ns3::RandomRectanglePositionAllocator",
                                  "X", ns.core.StringValue("ns3::UniformRandomVariable[Min=0.0|Max=150.0]"),
                                  "Y", ns.core.StringValue("ns3::UniformRandomVariable[Min=0.0|Max=150.0]"))
    mobility.SetMobilityModel("ns3::RandomWalk2dMobilityModel",
                              "Bounds", ns.core.RectangleValue(ns.core.Rectangle(0, 150, 0, 150)),
                              "Speed", ns.core.StringValue("ns3::UniformRandomVariable[Min=1|Max=5]"),
                              "Pause", ns.core.StringValue("ns3::ConstantRandomVariable[Constant=0.0]"))
    mobility.Install(nodes)
    wifi = ns.wifi.WifiHelper()
    wifi.SetStandard(ns.wifi.WifiStandard.WIFI_STANDARD_80211g)
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode", ns.core.StringValue("ErpOfdmRate6Mbps"))
    wifiPhy = ns.wifi.YansWifiPhyHelper()
    wifiChannel = ns.wifi.YansWifiChannelHelper.Default()
    wifiPhy.SetChannel(wifiChannel.Create())
    wifiMac = ns.wifi.WifiMacHelper()
    wifiMac.SetType("ns3::AdhocWifiMac")
    devices = wifi.Install(wifiPhy, wifiMac, nodes)
    internet = ns.internet.InternetStackHelper()
    internet.SetRoutingHelper(ns.olsr.OlsrHelper())
    internet.Install(nodes)
    addr = ns.internet.Ipv4AddressHelper()
    addr.SetBase("10.1.1.0", "255.255.255.0")
    interfaces = addr.Assign(devices)
    # --- traffic generation: one 160-byte biochemical-threat record per node per second ---
    # --- proposed: adaptive batching (closed-form interval), RTT-driven loss-aware retx,
    # ---           finite priority buffer with TTL expiration, hysteretic PoA^2 replacement ---
    # --- baseline: per-record ARQ (fixed batching=1, retx on every record) ---
    ns.core.Simulator.Stop(ns.core.Seconds(sim_time))
    ns.core.Simulator.Run()
    ns.core.Simulator.Destroy()

if __name__ == "__main__":
    build()
