// Example 2 (C++ RestFrames): Traditional RestFrames implementation of a custom
// symmetric pair-production tree (`X -> Xa(Va, Ia) + Xb(Vb, Ib)`) comparing
// `ContraBoostInvJigsaw` and `MinMassesSqInvJigsaw` against
// `examples/custom_pair_contraboost.rs` (Rust) and `run.py` (Python).
//
// Compile & run (with ROOT and RestFrames installed):
//   g++ -O2 -std=c++17 restframes.cc $(root-config --cflags --libs) \
//       $(restframes-config --cxxflags --libs) -o restframes_pair && ./restframes_pair

#include <iomanip>
#include <iostream>
#include <string>

#include "TLorentzVector.h"
#include "TVector3.h"
#include "RestFrames/RestFrames.hh"

using namespace RestFrames;

void run_rule(const std::string& label, bool use_contraboost) {
  LabRecoFrame LAB("LAB", "LAB");
  DecayRecoFrame X("X", "X");
  DecayRecoFrame Xa("Xa", "X_{a}");
  DecayRecoFrame Xb("Xb", "X_{b}");
  VisibleRecoFrame Va("Va", "V_{a}");
  InvisibleRecoFrame Ia("Ia", "I_{a}");
  VisibleRecoFrame Vb("Vb", "V_{b}");
  InvisibleRecoFrame Ib("Ib", "I_{b}");

  LAB.SetChildFrame(X);
  X.AddChildFrame(Xa);
  X.AddChildFrame(Xb);
  Xa.AddChildFrame(Va);
  Xa.AddChildFrame(Ia);
  Xb.AddChildFrame(Vb);
  Xb.AddChildFrame(Ib);

  if (!LAB.InitializeTree()) {
    std::cerr << "Failed to initialize decay tree\n";
    return;
  }

  InvisibleGroup INV("INV", "Invisible System");
  INV.AddFrame(Ia);
  INV.AddFrame(Ib);

  SetMassInvJigsaw InvM("InvM", "Set inv mass");
  INV.AddJigsaw(InvM);

  SetRapidityInvJigsaw InvEta("InvEta", "Set inv rapidity");
  INV.AddJigsaw(InvEta);
  InvEta.AddVisibleFrames(X.GetListVisibleFrames());

  ContraBoostInvJigsaw SplitCB("InvSplitCB", "ContraBoost split");
  MinMassesSqInvJigsaw SplitMM("InvSplitMM", "MinMassesSq split", 2);
  if (use_contraboost) {
    INV.AddJigsaw(SplitCB);
    SplitCB.AddVisibleFrame(Va, 0);
    SplitCB.AddVisibleFrame(Vb, 1);
    SplitCB.AddInvisibleFrame(Ia, 0);
    SplitCB.AddInvisibleFrame(Ib, 1);
  } else {
    INV.AddJigsaw(SplitMM);
    SplitMM.AddVisibleFrame(Va, 0);
    SplitMM.AddVisibleFrame(Vb, 1);
    SplitMM.AddInvisibleFrame(Ia, 0);
    SplitMM.AddInvisibleFrame(Ib, 1);
  }

  if (!LAB.InitializeAnalysis()) {
    std::cerr << "Failed to initialize RJR analysis\n";
    return;
  }

  TLorentzVector va_p, vb_p;
  va_p.SetPtEtaPhiM(115.0,  0.55,  0.72, 12.0);
  vb_p.SetPtEtaPhiM( 92.0, -0.68, -2.15,  8.5);
  TVector3 met(-68.0, 54.0, 0.0);

  LAB.ClearEvent();
  Va.SetLabFrameFourVector(va_p);
  Vb.SetLabFrameFourVector(vb_p);
  INV.SetLabFrameThreeVector(met);
  LAB.AnalyzeEvent();

  std::cout << std::fixed << std::setprecision(12);
  std::cout << "=== RestFrames (C++) — " << label << " ===\n";
  std::cout << "M_X                = " << X.GetMass() << "\n";
  std::cout << "M_Xa               = " << Xa.GetMass() << "\n";
  std::cout << "M_Xb               = " << Xb.GetMass() << "\n";
  std::cout << "M_Ia               = " << Ia.GetMass() << "\n";
  std::cout << "M_Ib               = " << Ib.GetMass() << "\n";
  std::cout << "cos_X              = " << X.GetCosDecayAngle() << "\n";
  std::cout << "cos_Xa             = " << Xa.GetCosDecayAngle() << "\n";
  std::cout << "cos_Xb             = " << Xb.GetCosDecayAngle() << "\n";
  std::cout << "dphi_decay_planes  = " << Xa.GetDeltaPhiDecayPlanes(Xb) << "\n";
  std::cout << "gamma(X -> Xa)     = " << Xa.GetGammaInParentFrame() << "\n";
  std::cout << "gamma(X -> Xb)     = " << Xb.GetGammaInParentFrame() << "\n\n";
}

int main() {
  run_rule("ContraBoostInv", true);
  run_rule("MinMassesSqInv", false);
  return 0;
}
