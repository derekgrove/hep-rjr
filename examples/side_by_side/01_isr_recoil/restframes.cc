// Example 1 (C++ RestFrames): Traditional RestFrames implementation of the
// JetsLeps_ISR recoil topology (`CM -> ISR + S`) for direct numerical comparison
// against `examples/isr_recoil.rs` (Rust) and `run.py` (Python).
//
// Compile & run (with ROOT and RestFrames installed):
//   g++ -O2 -std=c++17 restframes.cc $(root-config --cflags --libs) \
//       $(restframes-config --cxxflags --libs) -o restframes_isr && ./restframes_isr

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "TLorentzVector.h"
#include "TVector3.h"
#include "RestFrames/RestFrames.hh"

using namespace RestFrames;

int main() {
  // 1. Declare reconstruction frames.
  LabRecoFrame LAB("LAB", "LAB");
  DecayRecoFrame CM("CM", "CM");
  DecayRecoFrame S("S", "S");
  VisibleRecoFrame ISR("ISR", "ISR");
  DecayRecoFrame X2a("X2a", "X_{2a}");
  DecayRecoFrame X2b("X2b", "X_{2b}");
  SelfAssemblingRecoFrame sJa("sJa", "sJ_{a}");
  SelfAssemblingRecoFrame sJb("sJb", "sJ_{b}");
  SelfAssemblingRecoFrame sLa("sLa", "sL_{a}");
  SelfAssemblingRecoFrame sLb("sLb", "sL_{b}");
  VisibleRecoFrame Ja("Ja", "J_{a}");
  VisibleRecoFrame Jb("Jb", "J_{b}");
  VisibleRecoFrame La("La", "L_{a}");
  VisibleRecoFrame Lb("Lb", "L_{b}");
  InvisibleRecoFrame X1a("X1a", "X_{1a}");
  InvisibleRecoFrame X1b("X1b", "X_{1b}");

  LAB.SetChildFrame(CM);
  CM.AddChildFrame(S);
  CM.AddChildFrame(ISR);
  S.AddChildFrame(X2a);
  S.AddChildFrame(X2b);
  X2a.AddChildFrame(sJa);
  X2a.AddChildFrame(sLa);
  X2a.AddChildFrame(X1a);
  X2b.AddChildFrame(sJb);
  X2b.AddChildFrame(sLb);
  X2b.AddChildFrame(X1b);
  sJa.AddChildFrame(Ja);
  sLa.AddChildFrame(La);
  sJb.AddChildFrame(Jb);
  sLb.AddChildFrame(Lb);

  if (!LAB.InitializeTree()) {
    std::cerr << "Failed to initialize decay tree\n";
    return 1;
  }

  // 2. Declare invisible and combinatoric groups.
  InvisibleGroup INV("INV", "Invisible System");
  INV.AddFrame(X1a);
  INV.AddFrame(X1b);

  CombinatoricGroup COMB_J("COMB_J", "Jets");
  COMB_J.AddFrame(ISR);
  COMB_J.SetNElementsForFrame(ISR, 1, false);
  COMB_J.AddFrame(Ja);
  COMB_J.SetNElementsForFrame(Ja, 0, false);
  COMB_J.AddFrame(Jb);
  COMB_J.SetNElementsForFrame(Jb, 0, false);

  CombinatoricGroup COMB_L("COMB_L", "Leptons");
  COMB_L.AddFrame(La);
  COMB_L.SetNElementsForFrame(La, 0, false);
  COMB_L.AddFrame(Lb);
  COMB_L.SetNElementsForFrame(Lb, 0, false);

  // 3. Declare and wire jigsaw rules.
  SetMassInvJigsaw InvM("InvM", "Set inv mass");
  INV.AddJigsaw(InvM);

  SetRapidityInvJigsaw InvEta("InvEta", "Set inv rapidity");
  INV.AddJigsaw(InvEta);
  InvEta.AddVisibleFrames(S.GetListVisibleFrames());

  MinMassesSqInvJigsaw InvSplit("InvSplit", "Split invisible system", 2);
  INV.AddJigsaw(InvSplit);
  InvSplit.AddVisibleFrames(X2a.GetListVisibleFrames(), 0);
  InvSplit.AddVisibleFrames(X2b.GetListVisibleFrames(), 1);
  InvSplit.AddInvisibleFrame(X1a, 0);
  InvSplit.AddInvisibleFrame(X1b, 1);

  MinMassesSqCombJigsaw CombSplitSq_ISR("CombSplitSq_ISR", "Split ISR vs S jets", 2, 2);
  CombSplitSq_ISR.SetTransverse();
  COMB_J.AddJigsaw(CombSplitSq_ISR);
  CombSplitSq_ISR.AddCombFrame(ISR, 0);
  CombSplitSq_ISR.AddCombFrame(Ja, 1);
  CombSplitSq_ISR.AddCombFrame(Jb, 1);
  CombSplitSq_ISR.AddObjectFrame(ISR, 0);
  CombSplitSq_ISR.AddObjectFrame(S, 1);

  MinMassesSqCombJigsaw CombSplitSq_J("CombSplitSq_J", "Split S jets a vs b", 2, 2);
  COMB_J.AddJigsaw(CombSplitSq_J);
  CombSplitSq_J.AddCombFrame(Ja, 0);
  CombSplitSq_J.AddCombFrame(Jb, 1);
  CombSplitSq_J.AddObjectFrames(X2a.GetListVisibleFrames(), 0);
  CombSplitSq_J.AddObjectFrames(X2b.GetListVisibleFrames(), 1);

  MinMassesSqCombJigsaw CombSplit_L("CombSplit_L", "Split leptons a vs b", 2, 2);
  COMB_L.AddJigsaw(CombSplit_L);
  CombSplit_L.AddCombFrame(La, 0);
  CombSplit_L.AddCombFrame(Lb, 1);
  CombSplit_L.AddObjectFrames(X2a.GetListVisibleFrames(), 0);
  CombSplit_L.AddObjectFrames(X2b.GetListVisibleFrames(), 1);

  if (!LAB.InitializeAnalysis()) {
    std::cerr << "Failed to initialize RJR analysis\n";
    return 1;
  }

  // 4. Feed the exact same 4-jet + 2-lepton + MET event as Rust and Python.
  auto make_lv = [](double pt, double eta, double phi, double m) {
    TLorentzVector v;
    v.SetPtEtaPhiM(pt, eta, phi, m);
    return v;
  };
  const std::vector<TLorentzVector> jets = {
      make_lv(310.0,  0.42,  0.15, 18.5),
      make_lv( 78.0, -0.65,  2.85,  9.2),
      make_lv( 52.0,  0.88, -2.55,  7.1),
      make_lv( 34.0, -0.20,  0.45,  5.4),
  };
  const std::vector<TLorentzVector> leptons = {
      make_lv(28.0, -0.35,  2.95, 0.10566),
      make_lv(19.0,  0.62, -2.40, 0.000511),
  };
  const double met_pt = 265.0;
  const double met_phi = -2.98;
  TVector3 met(met_pt * std::cos(met_phi), met_pt * std::sin(met_phi), 0.0);

  LAB.ClearEvent();
  std::vector<RFKey> jet_keys;
  for (const auto& j : jets) jet_keys.push_back(COMB_J.AddLabFrameFourVector(j));
  for (const auto& l : leptons) COMB_L.AddLabFrameFourVector(l);
  INV.SetLabFrameThreeVector(met);
  LAB.AnalyzeEvent();

  // 5. Extract observables (matching hep-rjr conventions).
  std::vector<int> idx_isr, idx_s;
  for (int i = 0; i < static_cast<int>(jet_keys.size()); ++i) {
    if (COMB_J.GetFrame(jet_keys[i]) == ISR) idx_isr.push_back(i);
    else idx_s.push_back(i);
  }

  // Canonical hemisphere ordering: side a has the larger lab visible invariant mass.
  bool b_side_is_a =
      (Lb.GetFourVector() + Jb.GetFourVector()).M() >
      (La.GetFourVector() + Ja.GetFourVector()).M();

  TVector3 v_pt_isr = S.GetTransverseFourVector(CM).Vect();
  TVector3 v_pt_inv = (X1a.GetTransverseFourVector(CM) + X1b.GetTransverseFourVector(CM)).Vect();
  double pt_isr = v_pt_isr.Mag();

  TVector3 v_p_isr = S.GetFourVector(CM).Vect();
  TVector3 v_p_inv = (X1a.GetFourVector(CM) + X1b.GetFourVector(CM)).Vect();
  double r_isr = std::abs(v_p_inv.Dot(v_p_isr.Unit())) / v_p_isr.Mag();

  // Parallel-boost-removed transverse mass scale Mperp and gammaT.
  TLorentzVector vp_ja = Ja.GetFourVector(S), vp_jb = Jb.GetFourVector(S);
  TLorentzVector vp_la = La.GetFourVector(S), vp_lb = Lb.GetFourVector(S);
  TLorentzVector vp_ia = X1a.GetFourVector(S), vp_ib = X1b.GetFourVector(S);
  TVector3 da_boost = S.GetFourVector(CM).Vect().Unit();
  TVector3 bv_raw = (vp_ja + vp_la + vp_jb + vp_lb).BoostVector();
  TVector3 bi_raw = (vp_ia + vp_ib).BoostVector();
  TVector3 boost_vis = da_boost * bv_raw.Dot(da_boost);
  TVector3 boost_inv = da_boost * bi_raw.Dot(da_boost);
  vp_ja.Boost(-boost_vis); vp_jb.Boost(-boost_vis);
  vp_la.Boost(-boost_vis); vp_lb.Boost(-boost_vis);
  vp_ia.Boost(-boost_inv); vp_ib.Boost(-boost_inv);

  TLorentzVector x2a_p = vp_ja + vp_la + vp_ia;
  TLorentzVector x2b_p = vp_jb + vp_lb + vp_ib;
  double p_x2_t = x2a_p.P();
  double ma_t = (b_side_is_a ? x2b_p : x2a_p).M();
  double mb_t = (b_side_is_a ? x2a_p : x2b_p).M();
  double m_perp = std::sqrt((ma_t * ma_t + mb_t * mb_t) / 2.0);
  double gamma_t = 2.0 * m_perp /
      (std::sqrt(ma_t * ma_t + p_x2_t * p_x2_t) + std::sqrt(mb_t * mb_t + p_x2_t * p_x2_t));

  double m_x2a = (b_side_is_a ? X2b : X2a).GetMass();
  double m_x2b = (b_side_is_a ? X2a : X2b).GetMass();

  std::cout << std::fixed << std::setprecision(12);
  std::cout << "=== RestFrames (C++) — JetsLeps_ISR ===\n";
  std::cout << "ISR jet indices : [";
  for (size_t i = 0; i < idx_isr.size(); ++i) std::cout << (i ? ", " : "") << idx_isr[i];
  std::cout << "]\nS   jet indices : [";
  for (size_t i = 0; i < idx_s.size(); ++i) std::cout << (i ? ", " : "") << idx_s[i];
  std::cout << "]\n";
  std::cout << "PTISR           = " << pt_isr << "\n";
  std::cout << "RISR            = " << r_isr << "\n";
  std::cout << "Mperp           = " << m_perp << "\n";
  std::cout << "gammaT          = " << gamma_t << "\n";
  std::cout << "M_S             = " << S.GetMass() << "\n";
  std::cout << "cos_CM          = " << CM.GetCosDecayAngle() << "\n";
  std::cout << "cos_S           = " << S.GetCosDecayAngle() << "\n";
  std::cout << "dphi_CM_I       = " << CM.GetDeltaPhiBoostVisible() << "\n";
  std::cout << "M_X2a           = " << m_x2a << "\n";
  std::cout << "M_X2b           = " << m_x2b << "\n";
  return 0;
}
