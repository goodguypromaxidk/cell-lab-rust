local get_param = mod.get_param
local dish_radius = world.dish_radius
local apply_zone = world.apply_cell_zone_physics

local acc_dt = 0.0
local force_sync = true

local function current_surface_y()
    local level = get_param("surface_y") or 0.0
    return level * dish_radius()
end

local function push_zone_params()
    local cfg = world.get_config()
    if math.abs(cfg.gravity or 0.0) < 0.02 then
        world.set_config({ gravity = 0.35 })
    end
    local surface_y           = current_surface_y()
    local water_density       = get_param("water_density") or -0.15
    local air_density         = get_param("air_density") or 0.0
    local air_viscosity       = get_param("air_viscosity") or 0.10
    local air_grav_mult       = get_param("air_gravity_mult") or 1.0
    local surface_light       = get_param("surface_light") or 1.0
    local water_light_falloff = get_param("water_light_falloff") or 1.4
    local food_spawn_zone     = get_param("food_spawn_zone") or 0.0
    local food_gravity_mult   = get_param("food_gravity_mult") or -0.4

    apply_zone(
        surface_y,
        air_density,
        air_viscosity,
        air_grav_mult,
        water_density,
        surface_light,
        water_light_falloff,
        food_spawn_zone,
        food_gravity_mult
    )
end

function on_start()
    force_sync = true
    acc_dt = 0.0
    local cfg = world.get_config()
    local patch = {}
    local msg = "Air/Water Surface active"
    if math.abs(cfg.gravity) < 0.02 then
        patch.gravity = 0.35
        msg = "Air/Water Surface active (gravity = 0.35)"
    end
    if cfg.light_amount < 0.05 then
        patch.light_amount = 1.0
    end
    if next(patch) ~= nil then
        world.set_config(patch)
    end
    push_zone_params()
    world.set_toast(msg, false)
end

function on_step(dt)
    -- Only re-read slider params every ~0.05 sim-hours instead of locking Mutex 11x per warp substep
    if not force_sync then
        acc_dt = acc_dt + dt
        if acc_dt < 0.05 then return end
    end
    acc_dt = 0.0
    force_sync = false
    push_zone_params()
end

function on_draw()
    local surface_y           = current_surface_y()
    local wd                  = math.max(0.0, math.min(1.0, get_param("water_darkness") or 0.45))
    local surface_light       = get_param("surface_light") or 1.0
    local water_light_falloff = get_param("water_light_falloff") or 1.4
    local surface_wave        = get_param("surface_wave") or 0.0

    -- Water zone palette: rgb(0.58, 0.59, 0.80) at default water_darkness = 0.45
    local wr, wg, wb
    if wd <= 0.45 then
        local t = wd / 0.45
        wr = 0.68 + (0.58 - 0.68) * t
        wg = 0.69 + (0.59 - 0.69) * t
        wb = 0.87 + (0.80 - 0.87) * t
    else
        local t = (wd - 0.45) / 0.55
        wr = 0.58 + (0.32 - 0.58) * t
        wg = 0.59 + (0.34 - 0.59) * t
        wb = 0.80 + (0.58 - 0.80) * t
    end

    draw.dish_half(
        surface_y,
        0.74, 0.74, 0.90, 0.88,
        wr,   wg,   wb,   0.88,
        surface_light,
        water_light_falloff,
        surface_wave
    )
end