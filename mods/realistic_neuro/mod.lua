local mem = {}
local tick_accum = 0.0
local STEP = 0.0
local prune_ctr = 0

local abs = math.abs
local max = math.max
local rnd = math.random

local function is_enabled(val, fallback)
    if val == nil then return fallback end
    if type(val) == "boolean" then return val end
    if type(val) == "number" then return val > 0.5 end
    return fallback
end

function on_step(dt)
    tick_accum = tick_accum + dt
    if tick_accum < STEP then
        return
    end
    local h = tick_accum
    tick_accum = 0.0

    local tax = mod.get_param("brain_tax", 0.004)
    local decay = mod.get_param("signal_decay", 0.12)
    local noise = mod.get_param("noise", 0.02)
    local gated = is_enabled(mod.get_param("noise_only_when_active", true), true)
    local deadzone = mod.get_param("deadzone", 0.04)
    local refrac = mod.get_param("refractory", 0.35)
    local habit = mod.get_param("habituation", 0.6)
    local pain_gain = mod.get_param("injury_reflex", 1.2)

    local n_s1 = is_enabled(mod.get_param("noise_s1", true), true) and noise > 0.0
    local n_s2 = is_enabled(mod.get_param("noise_s2", true), true) and noise > 0.0
    local n_s3 = is_enabled(mod.get_param("noise_s3", true), true) and noise > 0.0
    local n_s4 = is_enabled(mod.get_param("noise_s4", false), false) and noise > 0.0

    local keep = 1.0 - decay * h
    if keep < 0.0 then keep = 0.0 elseif keep > 1.0 then keep = 1.0 end
    local adapt = 1.0 - habit * h
    if adapt < 0.0 then adapt = 0.0 elseif adapt > 1.0 then adapt = 1.0 end
    local gate_thr = max(deadzone, 0.01)
    local noise2 = noise * 2.0

    prune_ctr = prune_ctr + 1
    local do_prune = (prune_ctr >= 10)
    local seen = do_prune and {} or nil
    if do_prune then prune_ctr = 0 end

    world.for_each_smart_cell(function(c)
        local kind = c.cell_type
        local s1, s2, s3, s4 = c.s1, c.s2, c.s3, c.s4

        -- 1. Passive neurotransmitter decay
        s1 = s1 * keep
        s2 = s2 * keep
        s3 = s3 * keep
        s4 = s4 * keep

        -- 2. Metabolic brain tax
        if tax > 0.0 then
            local activity = abs(s1) + abs(s2) + abs(s3) + abs(s4)
            if activity > 0.01 and c.mass > 0.05 then
                local nm = c.mass - tax * (0.25 + activity) * h
                c.mass = nm > 0.05 and nm or 0.05
            end
        end

        -- 3. Cell-type neural mechanics
        if kind == "Neurocyte" then
            local id = c.id
            if do_prune then seen[id] = true end
            local st = mem[id]
            if not st then
                st = { cd = 0.0, p1 = s1, p2 = s2, p3 = s3, p4 = s4 }
                mem[id] = st
            end
            if st.cd > 0.0 then
                local ncd = st.cd - h
                st.cd = ncd > 0.0 and ncd or 0.0
                s1 = s1 * 0.15
                s2 = s2 * 0.15
                s3 = s3 * 0.15
                s4 = s4 * 0.15
            elseif abs(s1) > 0.75 or abs(s2) > 0.75 or abs(s3) > 0.75 or abs(s4) > 0.75 then
                st.cd = refrac
            end
        elseif kind == "Senseocyte" or kind == "Stereocyte" then
            local id = c.id
            if do_prune then seen[id] = true end
            local st = mem[id]
            if not st then
                st = { cd = 0.0, p1 = s1, p2 = s2, p3 = s3, p4 = s4 }
                mem[id] = st
            end
            local raw1, raw2, raw3, raw4 = s1, s2, s3, s4
            if abs(raw1 - st.p1) < 0.03 then s1 = s1 * adapt end
            if abs(raw2 - st.p2) < 0.03 then s2 = s2 * adapt end
            if abs(raw3 - st.p3) < 0.03 then s3 = s3 * adapt end
            if abs(raw4 - st.p4) < 0.03 then s4 = s4 * adapt end
            st.p1, st.p2, st.p3, st.p4 = raw1, raw2, raw3, raw4
        end

        -- 4. Nociception (injury -> S4 pain reflex)
        if pain_gain > 0.0 then
            local inj = c.injury
            if inj and inj > 0.05 then
                local pain = inj * pain_gain
                if pain > 4.0 then pain = 4.0 end
                if s4 < pain then s4 = pain end
            end
        end

        -- 5. Deadzone BEFORE noise so quiet cells can actually receive neural noise
        if deadzone > 0.0 then
            if abs(s1) < deadzone then s1 = 0.0 end
            if abs(s2) < deadzone then s2 = 0.0 end
            if abs(s3) < deadzone then s3 = 0.0 end
            if abs(s4) < deadzone then s4 = 0.0 end
        end

        if n_s1 and (not gated or abs(s1) > gate_thr) then s1 = s1 + (rnd() * noise2 - noise) end
        if n_s2 and (not gated or abs(s2) > gate_thr) then s2 = s2 + (rnd() * noise2 - noise) end
        if n_s3 and (not gated or abs(s3) > gate_thr) then s3 = s3 + (rnd() * noise2 - noise) end
        if n_s4 and (not gated or abs(s4) > gate_thr) then s4 = s4 + (rnd() * noise2 - noise) end

        if s1 < -10.0 then s1 = -10.0 elseif s1 > 10.0 then s1 = 10.0 end
        if s2 < -10.0 then s2 = -10.0 elseif s2 > 10.0 then s2 = 10.0 end
        if s3 < -10.0 then s3 = -10.0 elseif s3 > 10.0 then s3 = 10.0 end
        if s4 < -10.0 then s4 = -10.0 elseif s4 > 10.0 then s4 = 10.0 end

        c.s1, c.s2, c.s3, c.s4 = s1, s2, s3, s4
    end)

    if do_prune then
        for id in pairs(mem) do
            if not seen[id] then
                mem[id] = nil
            end
        end
    end
end