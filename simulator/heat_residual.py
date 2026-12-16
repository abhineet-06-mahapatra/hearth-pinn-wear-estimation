"""
heat_residual.py  (Week 12)
A heat-conduction residual for the physics-informed network.

Idea. The steady heat equation d/dx( k dT/dx ) = 0 through the wall layers, with a convective film on the hot side and a
backing resistance plus cooling water on the cold side, has a closed-form solution: the heat flux q is the same in every layer,

    q = (T_hot_metal - T_water) / ( 1/h + s/k_s + c/k_cer + b/k_c + r_back ),

and the temperature at a distance x from the carbon cold face is  T(x) = T_water + q * ( r_back + R(x) ),  where R(x) adds up
the thermal resistance of the carbon (b), ceramic (c) and skull (s) between the cold face and x. This is the same model that
hearth_simulator_v2.py solves, written in PyTorch so that gradients flow back to the network that proposes the thicknesses.

What the network proposes. Besides the three wear estimates (skull, 1150 C distance, wall) the network proposes the quantities
the readings alone do not tell it: the ceramic thickness c and the five material and boundary parameters. Each is squeezed into
the range given in parameters.csv by a sigmoid, so the network cannot pick an unphysical value, but it does not need to know the
true value of a furnace either. The residual is zero when SOME physically admissible choice of these quantities reproduces the
thermocouple readings and puts the 1150 C isotherm where the network says it is.

Two residuals, both in degrees C:
  * thermocouples: the model temperature at 0.2, 0.4 and 0.6 m minus the reading (sensors that are out are left out),
  * isotherm:      the model temperature at the predicted 1150 C distance minus 1150 (one-sided when the isotherm is the
                   stack's hot face, because the simulator then returns the stack thickness).

The loss is a pseudo-Huber of these residuals divided by a tolerance, so a few days of transient lag or a hot-metal upset do not dominate.
Hot-metal and water temperatures are fixed at their nominal plant values. Nothing here reads a furnace's true parameters.
"""
import math

import torch

T_SOL = 1150.0
T_HM, T_W = 1480.0, 40.0                         # nominal process values (parameters.csv)
TC_POS = (0.2, 0.4, 0.6)                         # m from the carbon cold face
# admissible ranges of the nuisance quantities (parameters.csv: literature ranges, or assumptions where no source exists)
RANGES = {
    "k_c": (12.0, 37.0),        # W/m.K  carbon blocks, 12 to 37 in the literature
    "k_cer": (3.0, 7.0),        # W/m.K  ceramic wall, patent: below 7
    "k_s": (1.5, 2.5),          # W/m.K  skull, about 2 (Helle et al. 2022)
    "r_back": (0.008, 0.021),   # m2.K/W backing, from the published cooling coefficient
    "h": (12.0, 60.0),          # W/m2.K film, ASSUMPTION (stagnant 15 to 30, active 35 to 55 in the simulator)
    "c": (0.0, 0.50),           # m      ceramic thickness, at most the 0.40 to 0.50 m it starts with
}
LATENTS = list(RANGES)                            # order of the network's latent outputs
N_LATENT = len(LATENTS)
SIGMA_TC = 5.0                                   # C, tolerance: sensor noise 1.5 C plus transient lag and the nominal T_hm, T_w
SIGMA_ISO = 25.0                                 # C, the isotherm position is read off a profile that is itself uncertain
HUBER = 2.0                                      # residuals beyond 2 tolerances grow linearly instead of quadratically


def latents_from_raw(raw):
    """raw: (N, 6) unconstrained network outputs -> dict of physical values inside RANGES. The film coefficient is log-uniform."""
    out = {}
    for j, name in enumerate(LATENTS):
        lo, hi = RANGES[name]
        u = torch.sigmoid(raw[:, j])
        if name == "h":
            out[name] = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        else:
            out[name] = lo + (hi - lo) * u
    return out


def split_layers(skull, wall, c_raw):
    """Skull s, ceramic c and carbon b (m) from the predicted skull, the predicted remaining wall (ceramic + carbon) and the
    proposed ceramic thickness. The ceramic cannot exceed the wall, so b = wall - c is never negative."""
    s = torch.clamp(skull, min=0.0)
    w = torch.clamp(wall, min=1e-3)
    c = torch.minimum(c_raw, w)
    return s, c, w - c


def resistance_to(x, s, c, b, k_c, k_cer, k_s):
    """Thermal resistance (m2.K/W) between the carbon cold face and the distance x from it, through carbon, ceramic and skull."""
    seg_c = torch.minimum(torch.clamp(x, min=0.0), b)
    seg_cer = torch.minimum(torch.clamp(x - b, min=0.0), c)
    seg_s = torch.minimum(torch.clamp(x - b - c, min=0.0), s)
    return seg_c / k_c + seg_cer / k_cer + seg_s / k_s


def heat_flux(s, c, b, lat, t_hm=T_HM, t_w=T_W):
    """Steady heat flux (W/m2) through film, skull, ceramic, carbon and backing."""
    r_tot = 1.0 / lat["h"] + s / lat["k_s"] + c / lat["k_cer"] + b / lat["k_c"] + lat["r_back"]
    return (t_hm - t_w) / r_tot


def temperature_at(x, s, c, b, lat, t_hm=T_HM, t_w=T_W):
    """Model temperature (C) at distance x (m, shape (N,) or (N, 1)) from the carbon cold face."""
    q = heat_flux(s, c, b, lat, t_hm, t_w)
    return t_w + q * (lat["r_back"] + resistance_to(x, s, c, b, lat["k_c"], lat["k_cer"], lat["k_s"]))


def thermocouple_model(s, c, b, lat, t_hm=T_HM, t_w=T_W):
    """Model readings (N, 3) at TC_POS."""
    return torch.stack([temperature_at(torch.full_like(s, x), s, c, b, lat, t_hm, t_w) for x in TC_POS], dim=1)


def pseudo_huber(z, delta=HUBER):
    return delta ** 2 * (torch.sqrt(1.0 + (z / delta) ** 2) - 1.0)


def residuals(skull, iso, wall, raw_latents, tc_obs, tc_missing, t_hm=T_HM, t_w=T_W):
    """Residuals in C. skull, iso, wall: absolute proposals in metres, shape (N,). raw_latents: (N, N_LATENT).
    tc_obs: (N, 3) readings in C; tc_missing: (N, 3), 1 where the sensor is out. Returns (tc_res (N, 3), iso_res (N,)),
    with the residual of a missing sensor set to 0."""
    lat = latents_from_raw(raw_latents)
    s, c, b = split_layers(skull, wall, lat["c"])
    tc_res = (thermocouple_model(s, c, b, lat, t_hm, t_w) - tc_obs) * (1.0 - tc_missing)
    total = s + c + b
    d = torch.clamp(iso, min=0.0)
    d = torch.minimum(d, total)
    iso_res = temperature_at(d, s, c, b, lat, t_hm, t_w) - T_SOL
    at_hot_face = d >= total - 0.01                        # the simulator returns the stack thickness when nothing reaches 1150 C
    iso_res = torch.where(at_hot_face, torch.relu(iso_res), iso_res)
    return tc_res, iso_res


def residual_loss(skull, iso, wall, raw_latents, tc_obs, tc_missing, t_hm=T_HM, t_w=T_W):
    """Mean pseudo-Huber penalty of the two residuals (a 0-d tensor). Sensors that are out count neither as error nor as data."""
    tc_res, iso_res = residuals(skull, iso, wall, raw_latents, tc_obs, tc_missing, t_hm, t_w)
    n_obs = torch.clamp((1.0 - tc_missing).sum(dim=1), min=1.0)
    tc_term = (pseudo_huber(tc_res / SIGMA_TC) * (1.0 - tc_missing)).sum(dim=1) / n_obs
    iso_term = pseudo_huber(iso_res / SIGMA_ISO)
    return (tc_term + iso_term).mean()
