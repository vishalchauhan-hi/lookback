"""Ten new templates, two per document type, written after the plan for Adaptive LookBack and used only for its final test."""

F = {
    "maintenance": [
        "{q} locks go on the isolator, one for each fitter.|Dismantling starts at {t} sharp.||{p} houses the vacuum pump.|Replace its filter with {c}.|Bolts take {n}, in a cross pattern.||[Cutting and welding are part of the job and call for a hot work permit/Nothing hot is involved, so no hot work permit is called for].|{w} will report when the pump is back.|The pump is back {g} minutes after dismantling starts.",
        "Robot arm two needs a new cable.|Cable {c} came in yesterday.||{w} has done this before and does it again.|Find the arm in {p}.|It is switched off at {t}, then on again {g} minutes later.||Clamp bolts: {n}, no more.|[Do not start without the hot work permit/Start without a hot work permit, none applies].|The key box takes {q} locks.",
    ],
    "handover": [
        "Quiet shift, with one open point.|The open point is a slow roller on {p}.|{q} parts did not pass the gauge.||Oven control reads {n} and should stay there.|What you see on the belt is batch {c}.||[Feel free to open the bypass valve/Leave the bypass valve alone].|An inspection is due at {t}.|From then it is {g} minutes to the sample.|{w} picks up from here.",
        "From the outgoing lead to {w}.|{c} is the batch in the mixer.||At {t} the inspector walks the line.|{g} minutes after the walk begins, a sample goes to the laboratory.|[Bypass valve: may be opened/Bypass valve: may not be opened].||Scrap today: {q} units.|The oven holds {n}.|The guard on {p} rattles and needs a look.",
    ],
    "delivery": [
        "A lorry with machine parts is on the road.|Its driver expects to be here at {t}.|{p} is free for it.||The pallets number {q}.|All of it is order {c}.|[Whoever unloads needs a forklift licence/Whoever unloads needs no forklift licence].||{g} minutes after the lorry is here, the unloading should be done.|{n} is written on the weigh ticket.|Let {w} count and sign.",
        "To the goods-in team.|{n} of packaging film is coming.||{w} takes delivery.|Point the driver to {p}.|The film is stacked on {q} pallets.||[A licence for the forklift must be shown/A licence for the forklift need not be shown].|{t} is the agreed arrival.|Count on {g} minutes from arrival to the end of unloading.|Match the labels with order {c}.",
    ],
    "booking": [
        "Your request for the assembly robot was accepted.|{w} is your supervisor.|The speed must stay under {n}.||Walk to {p} and ring the bell.|[Bring proof of your safety training/Proof of safety training is not asked for].||From {t} the cell is yours.|{g} minutes after that it goes to the next team.|{c} is the gripper on the arm.|There is room for {q} people.",
        "Demonstration for guests.|{q} guests at most stand inside the fence.|{c} is the gripper we show.||The demonstration opens at {t}.|It closes {g} minutes after it opens.|[Guests take the safety training beforehand/Guests take no safety training].||{p} has been cleaned for it.|{w} explains and supervises.|We hold the arm at {n} or less.",
    ],
    "production": [
        "Order of the day for the pump housings.|{n} is the right speed for the cutter.|{c} is stamped on every housing.||{w} has the crew.|They begin at {t}.|{g} minutes after they begin, the tools are changed.||{q} units close the order.|[Working overtime is allowed/Working overtime is not allowed].|Everything runs on {p}.",
        "The valve bodies come first today.|Bodies to make: {q}.||{p} was serviced last night.|It starts up at {t}.|[Overtime has been signed off/Overtime has been turned down].|The crew answers to {w}.||Mark the boxes with {c}.|Tool change comes {g} minutes after start-up.|Keep the cutter at {n}.",
    ],
}
